"""Paired square prologue for packed attention training with fixed RoPE tables."""

import math

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from .formats.qk_mxfp8 import make_qk_mxfp8_tensor
from .kernels.qk_prologue import _backward
from ._qk_mxfp8_projected import _backward_output, _project_output, _project_dw
from ._qk_mxfp8_schedule import PANELS, panel_plan


# Keep the inverse guard active even with TRITON_DEBUG=0.
@triton.jit(debug=True)
def _pair(DQ, DK, W, GAIN, SIN, COS, Q, QS, QR, K, KS, KR, DXQ, DXK, PARTIAL,
          T, TILES, ROWS: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
          SIN_K=None, COS_K=None, TK=None, K_TILES=None, PARTIAL_K=None, KV: tl.constexpr = False):
    # _backward indexes partials as [tiles, heads, D]. Adjust the base
    # per tile so Q and K share [tiles, 8 + HK, D] and a single reduction.
    pid = tl.program_id(0)
    stride: tl.constexpr = 8 + 2 * HK if DXK is None else 0
    if tl.program_id(1) == 0:
        if PARTIAL_K is not None:
            if pid >= TILES * 8:
                return
            da = PARTIAL
        else:
            da = PARTIAL + (pid // 8) * HK * D
        _backward(DQ, W, GAIN, SIN, COS, QR, None, Q, QS, DXQ, da, None, None,
                  T, 8 * D, D, 1, 0, 1, 1, D // 2, 1, D // 2, 1, 0, 0, 0,
                  8, D, ROWS, 1, False, True, True, True, False, False, 0, 0, 0, 0, 0, True, DX_HEADS=stride)
    else:
        if pid >= K_TILES * HK:
            return
        da = PARTIAL + (pid // HK + 1) * 8 * D if PARTIAL_K is None else PARTIAL_K
        dst = DXQ + 8 * D if DXK is None else DXK
        # One program owns each (token tile, K head). Both halves of dK
        # feed the row reduction before this program overwrites its own row.
        out_heads: tl.constexpr = 2 * HK if KV else stride
        src = dst if DK is None else DK
        in_heads: tl.constexpr = out_heads if DK is None else HK
        _backward(src, W + D, None, SIN_K, COS_K, KR, None, K, KS, dst, da,
                  None, None, TK, in_heads * D, D, 1, 0, 1, 0, D // 2, 1, D // 2, 1, 0, 0, 0,
                  HK, D, ROWS, 1, False, True, True, True, False, False, 0, 0, 0, 0, 0, False, DX_HEADS=out_heads)


@triton.jit
def _finish(DE, W, LOG_GAIN, DW, DG, HK: tl.constexpr, D: tl.constexpr, DE_K=None):
    h = tl.arange(0, 8)
    d = tl.arange(0, D)
    gain = tl.exp(tl.load(LOG_GAIN + h))
    w = tl.load(W + d)
    dq = tl.load(DE + h[:, None] * D + d[None, :])
    k_base = DE + 8 * D if DE_K is None else DE_K
    dk = tl.load(k_base + tl.arange(0, HK)[:, None] * D + d[None, :])
    tl.store(DG + h, tl.sum(dq * (w[None, :] * gain[:, None]), 1))
    tl.store(DW + d, tl.sum(dq * gain[:, None], 0))
    tl.store(DW + D + d, tl.sum(dk, 0))


def _launch(
    dq: torch.Tensor, dk: torch.Tensor | None, w: torch.Tensor, gain: torch.Tensor,
    sin: torch.Tensor, cos: torch.Tensor, q: torch.Tensor, qs: torch.Tensor, qr: torch.Tensor,
    k: torch.Tensor, ks: torch.Tensor, kr: torch.Tensor, dqkv=None, *, sin_k=None, cos_k=None, dkv=None,
):
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("expected packed THD state")
    t, h, d = q.shape
    tk, hk = k.shape[:2]
    if dk is None:
        if (dqkv is None) == (dkv is None):
            raise ValueError("in-place dK requires a single combined gradient buffer")
        buf = dkv if dqkv is None else dqkv
        if (buf.shape != (tk, (0 if dqkv is None else h) + 2 * hk, d)
                or buf.device != q.device or buf.dtype != torch.bfloat16 or not buf.is_contiguous()):
            raise ValueError("invalid combined gradient buffer")
    elif dk.shape != k.shape or dk.dtype != torch.bfloat16 or dk.device != q.device:
        raise ValueError("invalid key gradient")
    if sin_k is None and cos_k is None:
        if tk != t:
            raise ValueError("shared tables require equal token counts")
        sin_k, cos_k = sin, cos
    if (not t or not tk or sin_k is None or cos_k is None or h != 8 or hk not in (2, 8) or d not in (64, 128)
            or k.shape != (tk, hk, d) or dq.shape != q.shape
            or qs.shape != (t, h, d // 32) or ks.shape != (tk, hk, d // 32)
            or qr.shape != q.shape[:2] or kr.shape != k.shape[:2]
            or w.shape != (2, 1, d) or gain.shape != (8, 1, 1)
            or sin.shape != (t, d // 2) or cos.shape != sin.shape
            or sin_k.shape != (tk, d // 2) or cos_k.shape != sin_k.shape
            or any(x.device != q.device or not x.is_contiguous()
                   for x in (w, gain, sin, cos, sin_k, cos_k, q, qs, qr, k, ks, kr))
            or not q.is_cuda or dq.device != q.device
            or q.dtype != torch.uint8 or k.dtype != q.dtype
            or qs.dtype != torch.uint8 or ks.dtype != qs.dtype
            or dq.dtype != torch.float32
            or any(x.dtype != torch.float32 for x in (w, gain, sin, cos, sin_k, cos_k, qr, kr))):
        raise ValueError("expected contiguous packed square attention state")
    # Byte views preserve E4M3 storage across the operator boundary.
    q, k = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    rows = 8 if d == 128 and hk == 8 and t <= 8192 else 16
    tiles = triton.cdiv(q.size(0), rows)
    k_tiles = triton.cdiv(tk, rows)
    if dqkv is None:
        dxq = torch.empty_like(q, dtype=torch.bfloat16)
        dxk = torch.empty_like(k, dtype=torch.bfloat16) if dkv is None else dkv
    else:
        dxq = dqkv
        dxk = None
    dw, dg = torch.empty_like(w), torch.empty_like(gain)
    # Use separate reductions when the number of tiles differs, so a long
    # memory and a short query never need a padded gradient workspace.
    partial_k = None if tiles == k_tiles else w.new_empty((k_tiles, hk, d))
    partial = w.new_empty((tiles, 8 + hk if partial_k is None else 8, d))
    with torch.cuda.device(q.device.index):
        wrap_triton(_pair)[(max(tiles * 8, k_tiles * hk), 2)](
            dq.contiguous(), dk.contiguous() if dk is not None else None, w, gain, sin, cos, q, qs, qr, k, ks, kr,
            dxq, dxk, partial, q.size(0), tiles, rows, hk, d,
            sin_k, cos_k, tk, k_tiles, partial_k, dkv is not None, num_warps=4, enable_fp_fusion=False,
        )
        wrap_triton(_finish)[(1,)](
            partial.sum(0), w, gain, dw, dg, hk, d, None if partial_k is None else partial_k.sum(0),
            num_warps=4, enable_fp_fusion=False,
        )
    return dxq, dxk, dw, dg


@triton_op("rtx::qk_mxfp8_encoder_backward", mutates_args={})
def _pair_backward(
    dq: torch.Tensor, dk: torch.Tensor, w: torch.Tensor, gain: torch.Tensor,
    sin: torch.Tensor, cos: torch.Tensor, q: torch.Tensor, qs: torch.Tensor, qr: torch.Tensor,
    k: torch.Tensor, ks: torch.Tensor, kr: torch.Tensor,
    sin_k: torch.Tensor | None = None, cos_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr, sin_k=sin_k, cos_k=cos_k)


@triton_op("rtx::qk_mxfp8_combined_backward", mutates_args={})
def _group_backward(
    dy: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, maximum: torch.Tensor, inv: torch.Tensor,
    cu: torch.Tensor, v: torch.Tensor, vs: torch.Tensor, w: torch.Tensor, gain: torch.Tensor,
    sin: torch.Tensor, cos: torch.Tensor, q: torch.Tensor, qs: torch.Tensor, qr: torch.Tensor,
    k: torch.Tensor, ks: torch.Tensor, kr: torch.Tensor, bound: int, causal: bool, plan: int,
    out_scales: torch.Tensor | None = None, out_corr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ._qk_mxfp8_attention import _launch_packed_backward

    if (v.dtype != torch.uint8 or out.dtype != (torch.bfloat16 if out_scales is None else torch.uint8)
            or out.shape != q.shape
            or out.device != q.device or not out.is_contiguous()):
        raise ValueError("expected byte V payload and matching attention output")
    dq, dk, dqkv = _launch_packed_backward(
        q, qs, k, ks, None, None, out, maximum, inv, cu, cu, bound, 1 / math.sqrt(q.size(-1)), bound,
        mx_dp=True, do_square=True, v_payload=v.view(torch.float8_e4m3fn), v_scales=vs, mx_ds=True, mx_dv=True, qk_square=True,
        schedule=PANELS, projection_grad=dy, projection_weight=weight, causal=causal, plan=plan, direct_dv=True,
        out_scales=out_scales, out_corr=out_corr,
    )
    # V is final. The paired prologue finishes the K slice and writes Q.
    _, _, dw, dg = _launch(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr, dqkv)
    return dqkv, dw, dg


@_group_backward.register_fake
def _group_fake(dy, weight, out, maximum, inv, cu, v, vs, w, gain, sin, cos,
                q, qs, qr, k, ks, kr, bound, causal, plan, out_scales=None, out_corr=None):
    return dy.new_empty((q.size(0), 8 + 2 * k.size(1), q.size(2))), torch.empty_like(w), torch.empty_like(gain)


@triton_op("rtx::qk_mxfp8_combined_kv_backward", mutates_args={})
def _kv_backward(
    dy: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, maximum: torch.Tensor, inv: torch.Tensor,
    cu: torch.Tensor, v: torch.Tensor, vs: torch.Tensor, w: torch.Tensor, gain: torch.Tensor,
    sin: torch.Tensor, cos: torch.Tensor, q: torch.Tensor, qs: torch.Tensor, qr: torch.Tensor,
    k: torch.Tensor, ks: torch.Tensor, kr: torch.Tensor, sin_k: torch.Tensor, cos_k: torch.Tensor,
    cu_k: torch.Tensor, bound_k: int, bound: int, causal: bool, plan: int,
    out_scales: torch.Tensor | None = None, out_corr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ._qk_mxfp8_attention import _launch_packed_backward

    if (v.dtype != torch.uint8 or v.shape != k.shape or vs.shape != ks.shape
            or out.dtype != (torch.bfloat16 if out_scales is None else torch.uint8)
            or out.shape != q.shape or cu.shape != cu_k.shape or cu.ndim != 1
            or any(c.dtype != torch.int32 for c in (cu, cu_k))
            or any(t.device != q.device or not t.is_contiguous() for t in (v, vs, cu, cu_k, out))):
        raise ValueError("expected packed KV, matching offset slots and query-shaped output")
    dq, dk, dkv = _launch_packed_backward(
        q, qs, k, ks, None, None, out, maximum, inv, cu, cu_k, bound_k, 1 / math.sqrt(q.size(-1)), bound,
        mx_dp=True, do_square=True, v_payload=v.view(torch.float8_e4m3fn), v_scales=vs, mx_ds=True, mx_dv=True,
        qk_square=True, schedule=PANELS, projection_grad=dy, projection_weight=weight, causal=causal,
        plan=plan, direct_dv=True, combined_kv=True, out_scales=out_scales, out_corr=out_corr,
    )
    return _launch(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr, sin_k=sin_k, cos_k=cos_k, dkv=dkv)


@_kv_backward.register_fake
def _kv_fake(dy, weight, out, maximum, inv, cu, v, vs, w, gain, sin, cos,
             q, qs, qr, k, ks, kr, sin_k, cos_k, cu_k, bound_k, bound, causal, plan,
             out_scales=None, out_corr=None):
    return (dy.new_empty(q.shape), dy.new_empty((k.size(0), 2*k.size(1), k.size(2))),
            torch.empty_like(w), torch.empty_like(gain))


def _encode(q, k, w, gain, sin, cos, eps, cu, bound, *kv):
    from ._qk_mxfp8_square import square_forward
    a, sa, ra = square_forward(q, w[0].expand(*q.shape[1:]), sin, cos, eps, gain.flatten(), cu, bound)
    sin_k, cos_k, cu_k, bound_k = kv or (sin, cos, cu, bound)
    b, sb, rb = square_forward(k, w[1].expand(*k.shape[1:]), sin_k, cos_k, eps, None, cu_k, bound_k)
    return w, gain, sin, cos, a.view(torch.uint8), sa, ra, b.view(torch.uint8), sb, rb


class _Combined(torch.autograd.Function):
    """Own dQKV (self) or dKV (cross) across attention and prologue backward."""

    @staticmethod
    def forward(ctx, qkv, weight, w, gain, sin, cos, eps, cu, bound, causal, plan, pack_o, residual, *cross):
        from ._qk_mxfp8_pv import mx_pv_forward, pack_mx_pv_value

        choice = panel_plan(plan, PANELS, cu.numel() - 1)
        ctx.cross = bool(cross)
        ctx.mx_backward = pack_o.startswith("mx_")
        pack_o = pack_o.removeprefix("mx_")
        ctx.square = pack_o == "square"
        if cross:
            q, sin_k, cos_k, cu_k, bound_k = cross
            k, v = qkv.chunk(2, dim=1)
        else:
            hk = (qkv.size(1) - 8) // 2
            q, k, v = qkv.split((8, hk, hk), dim=1)
            cu_k, bound_k = cu, bound
        state = _encode(q, k, w, gain, sin, cos, eps, cu, bound, *cross[1:])
        a, sa, _, b, sb, _ = state[4:]
        packed_v = pack_mx_pv_value(v, cu_k, bound_k)
        results = mx_pv_forward(
            a, sa, b, sb, v, cu, cu_k, bound, bound_k, 1 / math.sqrt(q.size(-1)), packed_v=packed_v,
            causal=causal, paired=True, rows=choice.rows, stages=choice.stages, long_first=choice.long_first,
            output_storage=pack_o,
        )
        out, maximum, inv = results[:3]
        ctx.extra = len(results) - 3
        ctx.restore_o = choice.restore_o and ctx.needs_input_grad[1]
        ctx.save_for_backward(weight, out, maximum, inv, cu, packed_v[0].view(torch.uint8), packed_v[1],
                              *state, *cross[1:4], *results[3:])
        ctx.options = (*cross[4:], bound, causal, plan)
        return _project_output(out, weight, residual, *results[3:])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        dy = dy.contiguous()
        weight, out, *state = ctx.saved_tensors
        boundary = len(state) - ctx.extra
        out, scales, corr = _backward_output(out, state[boundary:], ctx.restore_o)
        skip = dy if ctx.needs_input_grad[12] else None
        if ctx.mx_backward:
            from ._qk_mxfp8_output_backward import mx_backward
            maximum, inv, cu, v, vs, w, gain, sin, cos, q, qs, qr, k, ks, kr, *kv = state[:boundary]
            bound, causal, plan = ctx.options[-3:]
            cu_k, bound_k = (kv[2], ctx.options[0]) if ctx.cross else (cu, bound)
            dweight, *grads = mx_backward(
                dy, weight, out, scales, maximum, inv, cu, cu_k, q, qs, k, ks, v, vs, bound, bound_k,
                causal, plan, ctx.square, ctx.needs_input_grad[1], [w, gain, sin, cos, qr, kr, *kv[:2]],
            )
            if not ctx.needs_input_grad[1]:
                dweight = None
            if ctx.cross:
                dq, dkv, dw, dg = grads
                return (dkv, dweight, dw, dg) + (None,) * 8 + (skip, dq, None, None, None, None)
            dqkv, dw, dg = grads
            return (dqkv, dweight, dw, dg) + (None,) * 8 + (skip,)
        dweight = _project_dw(out, scales, corr, dy) if ctx.needs_input_grad[1] else None
        if ctx.cross:
            dq, dkv, dw, dg = _kv_backward(dy, weight, out, *state[:boundary], *ctx.options, scales, corr)
            return (dkv, dweight, dw, dg) + (None,) * 8 + (skip, dq, None, None, None, None)
        dqkv, dw, dg = _group_backward(dy, weight, out, *state[:boundary], *ctx.options, scales, corr)
        return (dqkv, dweight, dw, dg) + (None,) * 8 + (skip,)


@torch.compiler.allow_in_graph
def combined_attention(*args):
    return _Combined.apply(*args)


@_pair_backward.register_fake
def _pair_fake(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr, sin_k=None, cos_k=None):
    return (torch.empty_like(q, dtype=torch.bfloat16), torch.empty_like(k, dtype=torch.bfloat16),
            torch.empty_like(w), torch.empty_like(gain))


class _Encoder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w, gain, sin, cos, eps, cu, bound, *kv):
        state = _encode(q, k, w, gain, sin, cos, eps, cu, bound, *kv)
        ctx.save_for_backward(*state, *kv[:2])
        a, sa, _, b, sb, _ = state[4:]
        return (make_qk_mxfp8_tensor(a.view(torch.float8_e4m3fn), sa, torch.float32),
                make_qk_mxfp8_tensor(b.view(torch.float8_e4m3fn), sb, torch.bfloat16))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dq, dk):
        return _pair_backward(dq, dk, *ctx.saved_tensors) + (None,) * (len(ctx.needs_input_grad) - 4)


@torch.compiler.allow_in_graph
def paired_prologue(*args):
    return _Encoder.apply(*args)
