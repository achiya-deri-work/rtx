"""Paired square prologue for packed attention training with fixed RoPE tables."""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from .formats.qk_mxfp8 import make_qk_mxfp8_tensor
from .kernels.qk_prologue import _backward
from ._qk_mxfp8_schedule import PANELS, panel_plan


# Keep the inverse guard active even with TRITON_DEBUG=0.
@triton.jit(debug=True)
def _pair(DQ, DK, W, GAIN, SIN, COS, Q, QS, QR, K, KS, KR, DXQ, DXK, PARTIAL,
          T, TILES, ROWS: tl.constexpr, HK: tl.constexpr, D: tl.constexpr):
    # _backward indexes partials as [tiles, heads, D]. Adjust the base
    # per tile so Q and K share [tiles, 8 + HK, D] and a single reduction.
    pid = tl.program_id(0)
    stride: tl.constexpr = 8 + 2 * HK if DXK is None else 0
    if tl.program_id(1) == 0:
        da = PARTIAL + (pid // 8) * HK * D
        _backward(DQ, W, GAIN, SIN, COS, QR, None, Q, QS, DXQ, da, None, None,
                  T, 8 * D, D, 1, 0, 1, 1, D // 2, 1, D // 2, 1, 0, 0, 0,
                  8, D, ROWS, 1, False, True, True, True, False, False, 0, 0, 0, 0, 0, True, DX_HEADS=stride)
    elif pid < TILES * HK:
        da = PARTIAL + (pid // HK + 1) * 8 * D
        dst = DXQ + 8 * D if DXK is None else DXK
        _backward(DK, W + D, None, SIN, COS, KR, None, K, KS, dst, da,
                  None, None, T, HK * D, D, 1, 0, 1, 0, D // 2, 1, D // 2, 1, 0, 0, 0,
                  HK, D, ROWS, 1, False, True, True, True, False, False, 0, 0, 0, 0, 0, False, DX_HEADS=stride)


@triton.jit
def _finish(DE, W, LOG_GAIN, DW, DG, HK: tl.constexpr, D: tl.constexpr):
    h = tl.arange(0, 8)
    d = tl.arange(0, D)
    gain = tl.exp(tl.load(LOG_GAIN + h))
    w = tl.load(W + d)
    dq = tl.load(DE + h[:, None] * D + d[None, :])
    dk = tl.load(DE + (8 + tl.arange(0, HK)[:, None]) * D + d[None, :])
    tl.store(DG + h, tl.sum(dq * (w[None, :] * gain[:, None]), 1))
    tl.store(DW + d, tl.sum(dq * gain[:, None], 0))
    tl.store(DW + D + d, tl.sum(dk, 0))


def _launch(
    dq: torch.Tensor, dk: torch.Tensor, w: torch.Tensor, gain: torch.Tensor,
    sin: torch.Tensor, cos: torch.Tensor, q: torch.Tensor, qs: torch.Tensor, qr: torch.Tensor,
    k: torch.Tensor, ks: torch.Tensor, kr: torch.Tensor, dqkv=None,
):
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("expected packed THD state")
    t, h, d = q.shape
    hk = k.shape[1]
    if (not t or h != 8 or hk not in (2, 8) or d not in (64, 128)
            or k.shape != (t, hk, d) or dq.shape != q.shape or dk.shape != k.shape
            or qs.shape != (t, h, d // 32) or ks.shape != (t, hk, d // 32)
            or qr.shape != q.shape[:2] or kr.shape != k.shape[:2]
            or w.shape != (2, 1, d) or gain.shape != (8, 1, 1)
            or sin.shape != (t, d // 2) or cos.shape != sin.shape
            or any(x.device != q.device or not x.is_contiguous()
                   for x in (w, gain, sin, cos, q, qs, qr, k, ks, kr))
            or not q.is_cuda or dq.device != q.device or dk.device != q.device
            or q.dtype != torch.uint8 or k.dtype != q.dtype
            or qs.dtype != torch.uint8 or ks.dtype != qs.dtype
            or dq.dtype != torch.float32 or dk.dtype != torch.bfloat16
            or any(x.dtype != torch.float32 for x in (w, gain, sin, cos, qr, kr))):
        raise ValueError("expected contiguous packed square attention state")
    # Byte views preserve E4M3 storage across the operator boundary.
    q, k = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    rows = 8 if d == 128 and hk == 8 and t <= 8192 else 16
    tiles = triton.cdiv(q.size(0), rows)
    if dqkv is None:
        dxq, dxk = torch.empty_like(q, dtype=torch.bfloat16), torch.empty_like(k, dtype=torch.bfloat16)
    else:
        dxq = dqkv
        dxk = None
    dw, dg = torch.empty_like(w), torch.empty_like(gain)
    partial = w.new_empty((tiles, 8 + hk, d))
    with torch.cuda.device(q.device.index):
        wrap_triton(_pair)[(tiles * 8, 2)](
            dq.contiguous(), dk.contiguous(), w, gain, sin, cos, q, qs, qr, k, ks, kr,
            dxq, dxk, partial, q.size(0), tiles, rows, hk, d, num_warps=4, enable_fp_fusion=False,
        )
        wrap_triton(_finish)[(1,)](partial.sum(0), w, gain, dw, dg, hk, d, num_warps=4, enable_fp_fusion=False)
    return dxq, dxk, dw, dg


@triton_op("rtx::qk_mxfp8_encoder_backward", mutates_args={})
def _pair_backward(
    dq: torch.Tensor, dk: torch.Tensor, w: torch.Tensor, gain: torch.Tensor,
    sin: torch.Tensor, cos: torch.Tensor, q: torch.Tensor, qs: torch.Tensor, qr: torch.Tensor,
    k: torch.Tensor, ks: torch.Tensor, kr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr)


@triton_op("rtx::qk_mxfp8_combined_backward", mutates_args={})
def _group_backward(
    dy: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, maximum: torch.Tensor, inv: torch.Tensor,
    cu: torch.Tensor, v: torch.Tensor, vs: torch.Tensor, w: torch.Tensor, gain: torch.Tensor,
    sin: torch.Tensor, cos: torch.Tensor, q: torch.Tensor, qs: torch.Tensor, qr: torch.Tensor,
    k: torch.Tensor, ks: torch.Tensor, kr: torch.Tensor, bound: int, causal: bool, plan: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ._qk_mxfp8_attention import _launch_packed_backward

    if (v.dtype != torch.uint8 or out.dtype != torch.bfloat16 or out.shape != q.shape
            or out.device != q.device or not out.is_contiguous()):
        raise ValueError("expected byte V payload and dense BF16 attention output")
    dq, dk, dqkv = _launch_packed_backward(
        q, qs, k, ks, None, None, out, maximum, inv, cu, cu, bound, 1 / math.sqrt(q.size(-1)), bound,
        mx_dp=True, do_square=True, v_payload=v.view(torch.float8_e4m3fn), v_scales=vs, mx_ds=True, mx_dv=True, qk_square=True,
        schedule=PANELS, projection_grad=dy, projection_weight=weight, causal=causal, plan=plan, direct_dv=True,
    )
    # Attention filled the V slice. The paired prologue writes only Q and K.
    _, _, dw, dg = _launch(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr, dqkv)
    return dqkv, dw, dg


@_group_backward.register_fake
def _group_fake(dy, weight, out, maximum, inv, cu, v, vs, w, gain, sin, cos,
                q, qs, qr, k, ks, kr, bound, causal, plan):
    return out.new_empty((q.size(0), 8 + 2 * k.size(1), q.size(2))), torch.empty_like(w), torch.empty_like(gain)


def _encode(q, k, w, gain, sin, cos, eps, cu, bound):
    from ._qk_mxfp8_square import square_forward
    a, sa, ra = square_forward(q, w[0].expand(*q.shape[1:]), sin, cos, eps, gain.flatten(), cu, bound)
    b, sb, rb = square_forward(k, w[1].expand(*k.shape[1:]), sin, cos, eps, None, cu, bound)
    return w, gain, sin, cos, a.view(torch.uint8), sa, ra, b.view(torch.uint8), sb, rb


class _Combined(torch.autograd.Function):
    """Own the full dQKV allocation across attention and prologue backward."""

    @staticmethod
    def forward(ctx, qkv, weight, w, gain, sin, cos, eps, cu, bound, causal, plan):
        from ._qk_mxfp8_pv import mx_pv_forward, pack_mx_pv_value

        choice = panel_plan(plan, PANELS, cu.numel() - 1)
        hk = (qkv.size(1) - 8) // 2
        q, k, v = qkv.split((8, hk, hk), dim=1)
        state = _encode(q, k, w, gain, sin, cos, eps, cu, bound)
        a, sa, _, b, sb, _ = state[4:]
        packed_v = pack_mx_pv_value(v, cu, bound)
        out, maximum, inv = mx_pv_forward(
            a, sa, b, sb, v, cu, cu, bound, bound, 1 / math.sqrt(q.size(-1)), packed_v=packed_v,
            causal=causal, paired=True, rows=choice.rows, stages=choice.stages, long_first=choice.long_first,
        )
        ctx.save_for_backward(weight, out, maximum, inv, cu, packed_v[0].view(torch.uint8), packed_v[1], *state)
        ctx.options = bound, causal, plan
        return F.linear(out.flatten(1), weight)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        dy = dy.contiguous()
        saved = ctx.saved_tensors
        dweight = dy.T @ saved[1].flatten(1) if ctx.needs_input_grad[1] else None
        dqkv, dw, dg = _group_backward(dy, *saved, *ctx.options)
        return dqkv, dweight, dw, dg, None, None, None, None, None, None, None


@torch.compiler.allow_in_graph
def combined_attention(*args):
    return _Combined.apply(*args)


@_pair_backward.register_fake
def _pair_fake(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr):
    return (torch.empty_like(q, dtype=torch.bfloat16), torch.empty_like(k, dtype=torch.bfloat16),
            torch.empty_like(w), torch.empty_like(gain))


class _Encoder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w, gain, sin, cos, eps, cu, bound):
        state = _encode(q, k, w, gain, sin, cos, eps, cu, bound)
        ctx.save_for_backward(*state)
        a, sa, _, b, sb, _ = state[4:]
        return (make_qk_mxfp8_tensor(a.view(torch.float8_e4m3fn), sa, torch.float32),
                make_qk_mxfp8_tensor(b.view(torch.float8_e4m3fn), sb, torch.bfloat16))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dq, dk):
        return (*_pair_backward(dq, dk, *ctx.saved_tensors), None, None, None, None, None)


@torch.compiler.allow_in_graph
def paired_prologue(*args):
    return _Encoder.apply(*args)
