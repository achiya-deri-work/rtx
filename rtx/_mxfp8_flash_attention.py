"""Projection-free square MXFP8 attention on packed BF16 operands."""
import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

from ._qk_mxfp8_attention import _launch_packed_backward, projected_layout
from ._qk_mxfp8_pv import mx_pv_forward, pack_mx_pv_value
from ._qk_mxfp8_schedule import PANELS
from .kernels.qk_mxfp8_ds import _square_mx, _square_row_scales


@triton.jit
def _pack_dout(DO, O, CU, DATA, CODES, DELTA, DQ, TOKENS,
               ST: tl.constexpr, SH: tl.constexpr, SD: tl.constexpr,
               H: tl.constexpr, D: tl.constexpr, M: tl.constexpr):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start, end = tl.load(CU + batch), tl.load(CU + batch + 1)
    if start + tile * M >= end:
        return
    t = start + tile * M + tl.arange(0, M)
    d = tl.arange(0, D)
    row = t * H + head
    valid = t[:, None] < end
    addr = row[:, None] * D + d[None, :]
    src = t[:, None].to(tl.int64) * ST + head * SH + d[None, :] * SD
    dy = tl.load(DO + src, valid, 0.).to(tl.float32)
    out = tl.load(O + addr, valid, 0.).to(tl.float32)
    tl.store(DQ + addr, 0., valid)
    data, codes = _square_mx(dy, M, D)
    scales = _square_row_scales(codes, M, D)
    tl.store(DATA + addr, data, valid)
    tl.store(CODES + row[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :], scales, valid)
    # dP and dV consume these exact bytes. Use the decoded operand for
    # dot(dO, O), matching the projected path even at quantization edges.
    scale = (scales.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    decoded = data.to(tl.float32).reshape(M, D // 32, 32) * scale[:, :, None]
    tl.store(DELTA + head * TOKENS + t, tl.sum(decoded.reshape(M, D) * out, 1), t < end)


@triton_op("rtx::mxfp8_flash_backward", mutates_args={})
def _backward(dout: Tensor, out: Tensor, maximum: Tensor, inv: Tensor, cu_q: Tensor, cu_k: Tensor,
              q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor, vs: Tensor,
              max_q: int, max_k: int, causal: bool, scale: float) -> tuple[Tensor, Tensor, Tensor]:
    return _launch_backward(dout, out, maximum, inv, cu_q, cu_k, q, qs, k, ks, v, vs, max_q, max_k, causal, scale)


def _launch_backward(dout, out, maximum, inv, cu_q, cu_k, q, qs, k, ks, v, vs, max_q, max_k, causal, scale,
                     *, gain_q=None, gain_k=None):
    if (cu_q.ndim != 1 or cu_q.shape != cu_k.shape or cu_q.dtype != torch.int32
            or cu_k.dtype != torch.int32 or not out.is_cuda
            or not projected_layout(q, k, cu_q.numel()-1, max_q, max_k, independent=True)
            or out.shape != q.shape or dout.shape != out.shape or k.shape != v.shape
            or out.dtype != torch.bfloat16 or dout.dtype != out.dtype or dout.device != out.device
            or maximum.shape != (q.size(1), q.size(0)) or maximum.shape != inv.shape
            or maximum.dtype != torch.float32 or inv.dtype != torch.float32
            or qs.shape != (*q.shape[:2], q.size(2)//32)
            or ks.shape != (*k.shape[:2], k.size(2)//32) or vs.shape != ks.shape
            or any(t.dtype != torch.uint8 for t in (q, qs, k, ks, v, vs))
            or any(t.device != out.device or not t.is_contiguous()
                   for t in (out, maximum, inv, cu_q, cu_k, q, qs, k, ks, v, vs))):
        raise ValueError("invalid packed MXFP8 attention backward state")
    tokens, heads, d = q.shape
    payload = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    codes = torch.empty_like(qs)
    delta = torch.empty_like(maximum)
    scratch = torch.empty_like(out, dtype=torch.float32)
    with torch.cuda.device(out.device):
        wrap_triton(_pack_dout)[(triton.cdiv(max_q, 64), heads, cu_q.numel()-1)](
            dout, out, cu_q, payload, codes, delta, scratch, tokens,
            *dout.stride(), heads, d, 64, num_warps=4,
        )
        return _launch_packed_backward(
            q, qs, k, ks, None, None, out, maximum, inv, cu_q, cu_k, max_k, scale, max_q,
            mx_dp=True, do_square=True, v_payload=v.view(torch.float8_e4m3fn), v_scales=vs,
            mx_ds=True, mx_dv=True, qk_square=True, schedule=PANELS, causal=causal,
            projection_state=(payload, codes, delta, scratch), gain_q=gain_q, gain_k=gain_k,
        )


@_backward.register_fake
def _fake(dout, out, maximum, inv, cu_q, cu_k, q, qs, k, ks, v, vs, max_q, max_k, causal, scale):
    return out.new_empty(q.shape, dtype=torch.float32), out.new_empty(k.shape), out.new_empty(v.shape)


class _Panels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, causal, scale):
        qm, qs = pack_mx_pv_value(q, cu_q, max_q)
        km, ks = pack_mx_pv_value(k, cu_k, max_k)
        vm, vs = pack_mx_pv_value(v, cu_k, max_k)
        qb, kb = qm.view(torch.uint8), km.view(torch.uint8)
        out, maximum, inv = mx_pv_forward(
            qb, qs, kb, ks, v, cu_q, cu_k, max_q, max_k, scale,
            packed_v=(vm, vs), causal=causal, paired=True,
        )
        ctx.save_for_backward(out, maximum, inv, cu_q, cu_k, qb, qs, kb, ks, vm.view(torch.uint8), vs)
        ctx.options = max_q, max_k, causal, scale
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        dq, dk, dv = _backward(dout, *ctx.saved_tensors, *ctx.options)
        # Round only at the public BF16 gradient boundary.
        return (dq.bfloat16() if ctx.needs_input_grad[0] else None,
                dk if ctx.needs_input_grad[1] else None,
                dv if ctx.needs_input_grad[2] else None, None, None, None, None, None, None)


@torch.compiler.allow_in_graph
def panels(*args):
    return _Panels.apply(*args)


class MXFP8FlashAttentionPlan(NamedTuple):
    """Immutable training plan returned by rtx.autotune.tune_mxfp8_flash_attention."""

    signature: tuple
    schedule: tuple[int, ...]


def _signature(q, k, v, batch, bound, causal, bound_k=None, window=(-1, -1)):
    from .attention import _plan_signature
    base = _plan_signature(q, k, v, batch, bound, bound, causal, None, None)
    if window != (-1, -1):
        base = (*base, "window", window)
    return base if bound_k is None else (*base, "cross", bound_k)


def mxfp8_flash_attention(
    q: Tensor, k: Tensor, v: Tensor, *, cu_seqlens_q: Tensor, max_seqlen_q: int,
    cu_seqlens_k: Tensor | None = None, max_seqlen_k: int | None = None,
    window_size: tuple[int, int] = (-1, -1),
    causal: bool = False, scale: float | None = None, plan: MXFP8FlashAttentionPlan | None = None,
) -> Tensor:
    """Packed SM120 training attention from post-RoPE BF16 Q, K and V.

    Return BF16 [Tq, Hq, D], with Hq in {4,8,12,16,24,32}. K and V have
    shape [Tk, Hkv, D] with Hkv dividing Hq and D=64 or 128. Custom
    score scales require 8:8 or 8:2 heads. Pass both K
    metadata arguments for independent packs. Omitting both shares Q's
    offsets and bound. Each int32 CUDA prefix sum starts at zero, ends
    at its token count and is nondecreasing. Empty slots are allowed.
    Supply 1–256 slots (up to 64 for custom scales) and a host upper bound of 1–8192 on each side.
    Offset values and length bounds must be valid on every replay.

    Use rtx.autotune.tune_mxfp8_flash_attention before compilation for
    an optional training plan with shared or independent offsets and standard scaling.

    Scores use scale (default 1/sqrt(D)). Causal masking aligns bottom
    right. window_size=(left, right) includes keys from i+Sk-Sq-left
    through i+Sk-Sq+right. -1 disables a side, causal clips right to 0.
    Finite windows require the standard scale. Fully masked rows return zero. Uses sequence-local 32x32 MXFP8
    scaling, FP32 dQ accumulation and first-order straight-through
    gradients. Atomic training reductions are nondeterministic.
    """
    from .attention import _normalize, _window
    causal, window = _window(window_size, causal)
    if q.ndim != 3:
        raise ValueError("mxfp8_flash_attention requires packed [T,H,D] inputs")
    if cu_seqlens_k is None and max_seqlen_k is None:
        if k.ndim != 3 or k.size(0) != q.size(0):
            raise ValueError("different token counts require cu_seqlens_k and max_seqlen_k")
        cu_seqlens_k, max_seqlen_k = cu_seqlens_q, max_seqlen_q
    if cu_seqlens_k is None or max_seqlen_k is None or max_seqlen_q is None:
        raise ValueError("supply both cu_seqlens and max_seqlen for each pack")
    shared = cu_seqlens_k is cu_seqlens_q and max_seqlen_q == max_seqlen_k
    mx, cu_q, cu_k, batch, mq, mk, scale = _normalize(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, scale)
    if mx:
        raise TypeError("supply ordinary BF16 Q/K after any normalization and RoPE")
    if (max_seqlen_q > 8192 or max_seqlen_k > 8192
            or not projected_layout(q, k, batch, mq, mk, independent=True, cute=True)):
        raise ValueError("expected nonempty packs, 4/8/12/16/24/32 query heads with divisible grouping, "
                         "1–256 slots and bounds in [1,8192]")
    if any(t.stride(2) != 1 or t.stride(1) != t.size(2)
           or t.stride(0) < t.size(1) * t.size(2) for t in (q, k, v)):
        raise ValueError("expected contiguous head rows, including views split from packed QKV")
    # pack_square_pv_value addresses source rows with signed int32 offsets.
    if any((t.size(0) - 1) * t.stride(0) + t.size(1) * t.size(2) > 2**31 for t in (q, k, v)):
        raise ValueError("packed source span exceeds int32 indexing, make the inputs contiguous")
    if torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled() and any(
            t.requires_grad for t in (q, k, v)):
        raise RuntimeError("MXFP8 attention backward uses atomic gradient accumulation")
    standard = scale == 1.0 / math.sqrt(q.size(2))
    if plan is not None and (not standard or not isinstance(plan, MXFP8FlashAttentionPlan)
                             or plan.signature != _signature(q, k, v, batch, max_seqlen_q, causal,
                                                              None if shared else max_seqlen_k, window)):
        raise ValueError("MXFP8 flash plan does not match the packed training call")
    extended = batch > 64 or q.size(1) != 8 or k.size(1) not in (2, 8)
    if extended and not standard:
        raise ValueError("this head geometry requires the standard score scale")
    if window != (-1, -1) and not standard:
        raise ValueError("sliding-window training requires the standard score scale")
    if standard and (shared or plan is not None or extended or window != (-1, -1)):
        from ._mxfp8_cute import attention
        return attention(q, k, v, cu_q, mq, causal=causal, mode=0,
                         plan=None if plan is None else plan.schedule,
                         cu_k=None if shared else cu_k, bound_k=0 if shared else mk, window=window)
    return panels(q, k, v, cu_q, cu_k, mq, mk, causal, scale)
