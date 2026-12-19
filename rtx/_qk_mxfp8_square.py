"""Experimental packed Q/K producer for transpose-invariant MX training."""
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from ._qk_mxfp8_schedule import PAIRED, WIDE_DQ
from .kernels.qk_mxfp8_packed import _store_gain
from .kernels.qk_mxfp8_ds import _square_mx, _square_row_scales
from .qk_prologue import _apply_branch, _encode_policy


@triton.jit
def _produce(X, W, SIN, COS, GAIN, CU, OUT, CODES, RSTD, H: tl.constexpr, D: tl.constexpr,
             EPS: tl.constexpr, WH: tl.constexpr, UNIFORM: tl.constexpr, MAX_Q: tl.constexpr, STRIDE: tl.constexpr, FIT=None):
    block, head, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if UNIFORM:
        start, end = b * MAX_Q, (b + 1) * MAX_Q
    else:
        start, end = tl.load(CU + b), tl.load(CU + b + 1)
        if start + block * 32 >= end:
            return
    token = start + block * 32 + tl.arange(0, 32)
    row = token * H + head
    d = tl.arange(0, D)
    valid = token < end
    x = tl.load(X + token[:, None] * STRIDE + head * D + d[None, :], valid[:, None], 0.).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) * (1. / D) + EPS)
    tl.store(RSTD + row, rstd, valid)
    weight = tl.load(W + head * WH + d).to(tl.float32)
    if GAIN is not None:
        weight = weight * tl.exp(tl.load(GAIN + head).to(tl.float32))
    x = (x * rstd[:, None]) * weight[None, :]
    # Split-half pairs become the final dimension for tl.split/join.
    lo, hi = tl.split(x.reshape(32, 2, D // 2).permute(0, 2, 1))
    pos = token[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :]
    sin = tl.load(SIN + pos, valid[:, None], 0.)
    cos = tl.load(COS + pos, valid[:, None], 0.)
    rotated = tl.join(lo * cos - hi * sin, hi * cos + lo * sin).permute(0, 2, 1).reshape(32, D)
    payload, codes = _square_mx(rotated, 32, D)
    if FIT is not None:
        _store_gain(rotated, payload, _square_row_scales(codes, 32, D), FIT, row, valid, 32, D)
    tl.store(OUT + row[:, None] * D + d[None, :], payload, valid[:, None])
    tl.store(CODES + row[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :],
             _square_row_scales(codes, 32, D), valid[:, None])


def _outputs(x):
    return (x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((*x.shape[:-1], x.size(-1)//32), dtype=torch.uint8),
            x.new_empty(x.shape[:-1], dtype=torch.float32))


@triton_op("rtx::qk_mxfp8_square_prologue", mutates_args={})
def square_forward(x: Tensor, affine: Tensor, sin: Tensor, cos: Tensor, eps: float,
                   gain: Tensor | None, cu: Tensor, bound: int) -> tuple[Tensor, Tensor, Tensor]:
    return _launch_square(x, affine, sin, cos, eps, gain, cu, bound)


def _launch_square(x, affine, sin, cos, eps, gain, cu, bound, fit=None):
    if (x.ndim != 3 or x.size(-1) not in (32, 64, 128) or x.stride(2) != 1
            or x.stride(1) != x.size(2) or x.stride(0) < x.size(1) * x.size(2)
            or affine.shape != x.shape[1:] or affine.stride(-1) != 1
            or sin.shape != (x.shape[0], x.size(-1) // 2)
            or cos.shape != sin.shape or not sin.is_contiguous() or not cos.is_contiguous()
            or any(t.device != x.device for t in (affine, sin, cos, cu))
            or cu.ndim != 1 or cu.dtype != torch.int32 or not cu.is_contiguous()
            or cu.numel() < 1 or bound < 0 or x.size(0) > (cu.numel() - 1) * bound
            or (gain is not None and (gain.device != x.device or gain.shape != (x.size(1),)
                                      or not gain.is_contiguous()))):
        raise ValueError("square QK requires packed THD rows and compact position tables")
    data, scales, rstd = _outputs(x)
    batch = cu.numel() - 1
    if x.numel():
        with torch.cuda.device(x.device.index):
            wrap_triton(_produce)[(triton.cdiv(bound, 32), x.size(1), batch)](
                x, affine, sin, cos, gain, cu, data, scales, rstd, x.size(1), x.size(2), eps,
                affine.stride(0), x.size(0) == batch * bound, bound, x.stride(0), fit, num_warps=4,
            )
    return data, scales, rstd


@square_forward.register_fake
def _square_fake(x, affine, sin, cos, eps, gain, cu, bound):
    return _outputs(x)


def square_prologue(layer, q, k, sin, cos, cu, bound, *, schedule=0):
    """Packed self-attention adapter for the private training experiment."""
    return square_qk(q, k, layer.rmsnorm_weight, layer.scales, sin, cos, cu, bound,
                     eps=layer.eps, state=layer.backward_state,
                     tuning_policy=layer.tuning_policy, schedule=schedule)


def square_qk(q, k, affine, log_gain, sin, cos, cu, bound, *, eps, state, tuning_policy, schedule, kv=None):
    if (q.ndim != 3 or k.ndim != 3 or q.device != k.device or q.dtype != k.dtype
            or (kv is None and q.shape[0] != k.shape[0]) or q.shape[-1] != k.shape[-1] or cu.ndim != 1
            or not cu.is_contiguous() or cu.dtype != torch.int32 or cu.device != q.device
            or (cu.numel() - 1) * bound < q.shape[0]):
        raise ValueError("expected packed Q/K and matching self-attention offsets")
    # The logical Q dtype controls the dense tangent that autograd accepts.
    # Stored E4M3 bytes and scales are independent of this choice.
    wide_dq = schedule in WIDE_DQ
    if wide_dq and q.dtype != torch.bfloat16:
        raise ValueError("wide dQ requires a BF16 source")
    if (schedule in PAIRED and state == "output" and (tuning_policy is None or tuning_policy is False)
            and (kv is None or not (kv[0].requires_grad or kv[1].requires_grad))
            and not sin.requires_grad and not cos.requires_grad and k.size(1) in (2, 8)
            and q.size(1) == 8 and q.size(2) in (64, 128) and k.dtype == torch.bfloat16 and q.size(0) > 0
            and affine.shape == (2, 1, q.size(2)) and log_gain.shape == (8, 1, 1)
            and affine.is_contiguous() and log_gain.is_contiguous()):
        from ._qk_mxfp8_encoder import paired_prologue
        return paired_prologue(q, k, affine, log_gain, sin, cos, eps, cu, bound, *(kv or ()))
    policy = _encode_policy(tuning_policy)

    def branch(x, weight, gain, sin, cos, cu, bound):
        return _apply_branch(x, weight.expand(x.size(1), -1), sin, cos, eps, True,
                             state, policy, "THD", gain, cu, bound, wide_dq and gain is not None)

    return (branch(q, affine[0], log_gain[:, 0, 0], sin, cos, cu, bound),
            branch(k, affine[1], None, *(kv or (sin, cos, cu, bound))))


class _PackUnnormalized(torch.autograd.Function):
    """Pass through the rotation VJP and save only the selected gain operand."""

    @staticmethod
    def forward(ctx, x, log_gain, cu, bound, state, query):
        from ._qk_mxfp8_pv import pack_mx_pv_value
        from .formats.qk_mxfp8 import make_qk_mxfp8_tensor

        gain = None if log_gain is None else log_gain.flatten()[None, :, None].exp()
        value = x if gain is None else x.float() * gain
        payload, scales = pack_mx_pv_value(value.contiguous(), cu, bound)
        ctx.input_dtype = x.dtype
        ctx.save_for_backward(gain)
        if ctx.needs_input_grad[1]:
            if state == "input":
                ctx.save_for_backward(gain, x)
            else:
                ctx.save_for_backward(gain, payload.view(torch.uint8), scales)
        dtype = torch.float32 if query else torch.bfloat16
        return make_qk_mxfp8_tensor(payload, scales, dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        gain, *saved = ctx.saved_tensors
        grad = dy.bfloat16().float()
        dlog = None
        if saved:
            if len(saved) == 1:
                value = saved[0].float() * gain
            else:
                data, codes = saved
                blocks = data.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
                value = (blocks * codes.view(torch.float8_e8m0fnu).float()[..., None]).flatten(-2)
            dlog = (grad * value).sum((0, 2)).view(-1, 1, 1)
        dx = grad if gain is None else grad * gain
        return dx.to(ctx.input_dtype), dlog, None, None, None, None


@torch.compiler.allow_in_graph
def _pack_unnormalized(*args):
    return _PackUnnormalized.apply(*args)


def unnormalized_qk(q, k, log_gain, sin, cos, cu, bound, state, *, kv=None):
    def rotate(x, sin, cos):
        if sin is None:
            return x
        lo, hi = x.float().chunk(2, dim=-1)
        c, s = cos[:, None], sin[:, None]
        return torch.cat((lo * c - hi * s, hi * c + lo * s), -1)

    sin_k, cos_k, cu_k, bound_k = kv or (sin, cos, cu, bound)
    return (_pack_unnormalized(rotate(q, sin, cos), log_gain, cu, bound, state, True),
            _pack_unnormalized(rotate(k, sin_k, cos_k), None, cu_k, bound_k, state, False))
