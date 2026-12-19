"""Experimental per-vector correction for packed MXFP8 training.

The gain is detached. Quantization uses an identity straight-through derivative.
Only the private study calls this path. Public attention and its schemas stay unchanged.
"""

import torch
import triton
from torch import Tensor
from torch.library import custom_op, triton_op, wrap_triton

from ._mxfp8_flash_attention import _launch_backward
from ._qk_mxfp8_attention import projected_layout
from ._qk_mxfp8_encoder import _pair_backward
from ._qk_mxfp8_pv import _forward_outputs, _launch_pv, _value_outputs, pack_mx_pv_value
from ._qk_mxfp8_square import _launch_square, _outputs, square_forward
from .kernels.qk_mxfp8_packed import pack_square_pv_value


def _packed(x):
    return (*_value_outputs(x), x.new_empty(x.shape[:2], dtype=torch.float16))


@triton_op("rtx::experimental_gain_pack", mutates_args={})
def pack_gain(x: Tensor, cu: Tensor, bound: int) -> tuple[Tensor, Tensor, Tensor]:
    t, h, d = x.shape
    if (
        d not in (64, 128)
        or h not in (2, 8)
        or x.dtype != torch.bfloat16
        or x.stride(2) != 1
        or x.stride(1) != d
        or x.stride(0) < h * d
        or (t - 1) * x.stride(0) + h * d > 2**31
        or cu.ndim != 1
        or cu.dtype != torch.int32
        or not cu.is_contiguous()
        or cu.device != x.device
        or not 1 <= bound <= 8192
        or not 0 < t <= (cu.numel() - 1) * bound
    ):
        raise ValueError("expected packed BF16 head rows and colocated int32 offsets")
    data, codes, gain = _packed(x)
    with torch.cuda.device(x.device):
        wrap_triton(pack_square_pv_value)[(triton.cdiv(bound, 64), h, cu.numel() - 1)](
            x, data, codes, cu, h, d, 64, x.stride(0), gain, num_warps=4
        )
    return data, codes, gain


@pack_gain.register_fake
def _pack_fake(x, cu, bound):
    return _packed(x)


def _check_gains(q, k, gq, gk):
    for x, g in ((q, gq), (k, gk)):
        if g is not None and (
            g.dtype != torch.float16
            or g.shape != x.shape[:2]
            or g.device != x.device
            or not g.is_contiguous()
        ):
            raise ValueError("expected one contiguous FP16 gain per head row")


@custom_op("rtx::experimental_gain_forward", mutates_args=(), device_types="cuda")
def _forward(
    q: Tensor,
    qs: Tensor,
    k: Tensor,
    ks: Tensor,
    v: Tensor,
    vs: Tensor,
    cu: Tensor,
    bound: int,
    gq: Tensor | None,
    gk: Tensor,
    causal: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _check_gains(q, k, gq, gk)
    return _launch_pv(
        q,
        qs,
        k,
        ks,
        v,
        vs,
        cu,
        cu,
        bound,
        q.size(-1) ** -0.5,
        causal,
        True,
        0,
        0,
        False,
        "bf16",
        gain_q=gq,
        gain_k=gk,
    )


@_forward.register_fake
def _forward_fake(q, qs, k, ks, v, vs, cu, bound, gq, gk, causal):
    return _forward_outputs(q, True)


@triton_op("rtx::experimental_gain_backward", mutates_args={})
def _backward(
    dout: Tensor,
    out: Tensor,
    maximum: Tensor,
    inv: Tensor,
    cu: Tensor,
    q: Tensor,
    qs: Tensor,
    k: Tensor,
    ks: Tensor,
    v: Tensor,
    vs: Tensor,
    gq: Tensor | None,
    gk: Tensor,
    bound: int,
    causal: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _check_gains(q, k, gq, gk)
    return _launch_backward(
        dout,
        out,
        maximum,
        inv,
        cu,
        cu,
        q,
        qs,
        k,
        ks,
        v,
        vs,
        bound,
        bound,
        causal,
        q.size(-1) ** -0.5,
        gain_q=gq,
        gain_k=gk,
    )


@_backward.register_fake
def _backward_fake(dout, out, maximum, inv, cu, q, qs, k, ks, v, vs, gq, gk, bound, causal):
    return out.new_empty(q.shape, dtype=torch.float32), out.new_empty(k.shape), out.new_empty(v.shape)


def _attend(ctx, q, qs, k, ks, v, cu, bound, gq, gk, causal, extra=()):
    vm, vs = pack_mx_pv_value(v, cu, bound)
    qb, kb, vb = (x.view(torch.uint8) for x in (q, k, vm))
    out, maximum, inv = _forward(qb, qs, kb, ks, vb, vs, cu, bound, gq, gk, causal)
    ctx.save_for_backward(out, maximum, inv, cu, qb, qs, kb, ks, vb, vs, gq, gk, *extra)
    ctx.options = bound, causal
    return out


class _Gain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu, bound, both, causal):
        if both:
            qm, qs, gq = pack_gain(q, cu, bound)
        else:
            qm, qs = pack_mx_pv_value(q, cu, bound)
            gq = None
        km, ks, gk = pack_gain(k, cu, bound)
        return _attend(ctx, qm, qs, km, ks, v, cu, bound, gq, gk, causal)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        dq, dk, dv = _backward(dout, *ctx.saved_tensors, *ctx.options)
        return dq.bfloat16(), dk, dv, None, None, None, None


@torch.compiler.allow_in_graph
def _apply(*args):
    return _Gain.apply(*args)


def _validate(q, k, v, cu, bound, causal, *, cu_k=None, bound_k=0, cute=False):
    """Validate packed BF16 rows at standard score scale."""
    from .attention import _normalize

    mx, cu, _, batch, mq, mk, _ = _normalize(
        q, k, v, cu, cu if cu_k is None else cu_k, bound, bound if cu_k is None else bound_k, causal, None
    )
    if (
        mx
        or bound > 8192
        or not projected_layout(q, k, batch, mq, mk, independent=cu_k is not None, cute=cute)
        or any(
            t.stride(2) != 1
            or t.stride(1) != t.size(2)
            or t.stride(0) < t.size(1) * t.size(2)
            or (t.size(0) - 1) * t.stride(0) + t.size(1) * t.size(2) > 2**31
            for t in (q, k, v)
        )
    ):
        raise ValueError("expected matching packed BF16 Q/K/V rows")
    if (
        torch.are_deterministic_algorithms_enabled()
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (q, k, v))
    ):
        raise RuntimeError("gain attention uses atomic training reductions")
    return cu


def gain_attention(q, k, v, cu, bound, *, both=True, causal=False):
    cu = _validate(q, k, v, cu, bound, causal)
    return _apply(q, k, v, cu, bound, both, causal)


@triton_op("rtx::experimental_gain_prologue", mutates_args={})
def _prologue(
    x: Tensor,
    weight: Tensor,
    sin: Tensor,
    cos: Tensor,
    eps: float,
    log_gain: Tensor | None,
    cu: Tensor,
    bound: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    fit = x.new_empty(x.shape[:2], dtype=torch.float16)
    return (*_launch_square(x, weight, sin, cos, eps, log_gain, cu, bound, fit), fit)


@_prologue.register_fake
def _prologue_fake(x, weight, sin, cos, eps, log_gain, cu, bound):
    return (*_outputs(x), x.new_empty(x.shape[:2], dtype=torch.float16))


class _PrologueGain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, w, log_gain, sin, cos, eps, cu, bound, both, causal):
        query = (q, w[0].expand(*q.shape[1:]), sin, cos, eps, log_gain.flatten(), cu, bound)
        if both:
            qm, qs, qr, gq = _prologue(*query)
        else:
            qm, qs, qr = square_forward(*query)
            gq = None
        km, ks, kr, gk = _prologue(k, w[1].expand(*k.shape[1:]), sin, cos, eps, None, cu, bound)
        return _attend(ctx, qm, qs, km, ks, v, cu, bound, gq, gk, causal, (w, log_gain, sin, cos, qr, kr))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        *state, w, log_gain, sin, cos, qr, kr = ctx.saved_tensors
        dq, dk, dv = _backward(dout, *state, *ctx.options)
        q, qs, k, ks = state[4:8]
        # The fitted multipliers act on scores. Invert only the original
        # prologue when reconstructing inputs from unmodified Q and K bytes.
        dxq, dxk, dw, dg = _pair_backward(dq, dk, w, log_gain, sin, cos, q, qs, qr, k, ks, kr)
        return dxq, dxk, dv, dw, dg, None, None, None, None, None, None, None


@torch.compiler.allow_in_graph
def _apply_prologue(*args):
    return _PrologueGain.apply(*args)


def prologue_gain_attention(q, k, v, w, log_gain, sin, cos, eps, cu, bound, *, both=True, causal=False):
    """Private square prologue with output reconstruction and fixed RoPE tables."""
    cu = _validate(q, k, v, cu, bound, causal)
    _validate_prologue(q, w, log_gain, sin, cos, eps)
    return _apply_prologue(q, k, v, w, log_gain, sin, cos, eps, cu, bound, both, causal)


def _validate_prologue(q, w, log_gain, sin, cos, eps):
    if (
        w.shape != (2, 1, q.size(2))
        or log_gain.shape != (q.size(1), 1, 1)
        or sin.shape != (q.size(0), q.size(2) // 2)
        or cos.shape != sin.shape
        or sin.requires_grad
        or cos.requires_grad
        or not eps > 0
        or any(
            t.device != q.device or not t.is_contiguous() or t.dtype != torch.float32
            for t in (w, log_gain, sin, cos)
        )
    ):
        raise ValueError("expected shared FP32 affine, log gains and fixed compact FP32 RoPE tables")
