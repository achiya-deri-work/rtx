"""Tensor-only Triton operators beneath the logical MX Q/K autograd boundary."""

import math

import torch
import triton
from torch import Tensor
from torch.library import triton_op, wrap_triton
from triton.tools.tensor_descriptor import TensorDescriptor

from ._qk_mxfp8_schedule import ENCODER, FUSED_ZERO, PAIRED, PANELS, SCHEDULES, WIDE_DQ, panel_plan, supports_cute, supports_panels, uniform_panels
from .attention import _check_arch
from .kernels.qk_mxfp8_attention import _backward, _forward
from .kernels.qk_mxfp8_packed import (
    pack_value_gradient_operand, packed_backward, packed_forward, prepare_gradients, prepare_token_gradients,
    reduce_kv, matched_delta, restore_half_dq,
)


def _buffers(q, k):
    # Byte views keep the registered operator ABI independent of TorchAO and
    # expose E4M3 data to dispatcher tooling that operates on ordinary dtypes.
    return q.payload.view(torch.uint8), q.scales, k.payload.view(torch.uint8), k.scales


def _strides(t):
    return (0, *t.stride()) if t.ndim == 3 else t.stride()


def _uniform_mha(q, k, batch, max_q, max_k):
    # Equality with the sum of the upper bounds proves every sequence is full.
    return (batch in (16, 32) and max_q == max_k == 1024
            and q.shape == k.shape == (batch * 1024, 8, 128))


def _long_uniform_mha(q, k, batch, max_q, max_k):
    # Supplemental long-context screens keep total input tokens fixed at 32K.
    return ((batch, max_q) in ((8, 4096), (4, 8192)) and max_q == max_k
            and q.shape == k.shape == (batch * max_q, 8, 128))


def projected_layout(q, k, batch, max_q, max_k, *, independent=False, cute=False):
    supports = supports_cute if cute else supports_panels
    return (q.ndim == k.ndim == 3 and q.shape[2] == k.shape[2]
            and (independent or (q.size(0) == k.size(0) and max_q == max_k))
            and supports(q.shape[1], k.shape[1], q.shape[2], batch, max_q, q.size(0))
            and supports(q.shape[1], k.shape[1], q.shape[2], batch, max_k, k.size(0)))


def _use_packed_schedule(q, qs, k, ks, v, cu_q, max_q, max_k, causal, scale):
    if cu_q is None or q.device.type != "cuda" or not causal:
        return False
    h, d = q.shape[-2:]
    batch = cu_q.shape[0] - 1
    packed = (batch == 16 and (h, k.shape[-2], d) in ((8, 8, 128), (8, 2, 64))
              and 512 <= max_q <= 2048 and 512 <= max_k <= 2048
              and 8 * max_q <= q.shape[0] <= 16 * max_q
              and 8 * max_k <= k.shape[0] <= 16 * max_k)
    return (
        (packed or _uniform_mha(q, k, batch, max_q, max_k))
        and scale == 1. / math.sqrt(d)
        and all(t.is_contiguous() for t in (q, qs, k, ks, v))
        and torch.cuda.get_device_properties(q.device).multi_processor_count == 170
    )


def _forward_outputs(q, v, save_stats):
    out = v.new_empty(q.shape)
    shape = q.shape[:-1] if save_stats else (0,)
    maximum = v.new_empty(shape, dtype=torch.float32)
    return out, maximum, torch.empty_like(maximum)


@torch.library.custom_op("rtx::qk_mxfp8_tma_forward", mutates_args=(), device_types="cuda")
def _tma_forward(
    q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor, cu_q: Tensor, cu_k: Tensor,
    max_q: int, scale: float, save_stats: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    # Torch 2.14.1's AOT Triton HOP drops the host descriptor metadata. Build
    # it from this call's real pointers inside the CUDA dispatch boundary.
    _check_arch(q.device)
    q, k = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    out, maximum, inv = _forward_outputs(q, v, save_stats)
    d = q.shape[-1]
    k_desc = v_desc = None
    if k.data_ptr() % 16 == 0 and v.data_ptr() % 16 == 0:
        k_desc = TensorDescriptor.from_tensor(k.flatten(1), [64, d])
        v_desc = TensorDescriptor.from_tensor(v.flatten(1), [64, d])
    grid = (triton.cdiv(max_q, 64), q.shape[1], cu_q.numel() - 1)
    with torch.cuda.device(q.device.index):
        packed_forward[grid](
            q, qs, k, ks, v, out, maximum if save_stats else None, inv if save_stats else None,
            cu_q, cu_k, k_desc, v_desc, q.shape[1], k.shape[1], d, scale, 64, 64,
            num_warps=4, num_stages=2 if k_desc is not None else 1,
        )
    return out, maximum, inv


@_tma_forward.register_fake
def _tma_forward_fake(q, qs, k, ks, v, cu_q, cu_k, max_q, scale, save_stats):
    return _forward_outputs(q, v, save_stats)


@triton_op("rtx::qk_mxfp8_attention_forward", mutates_args={})
def _forward_op(
    q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor,
    cu_q: Tensor | None, cu_k: Tensor | None, max_q: int, max_k: int,
    causal: bool, scale: float, save_stats: bool, tile: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    fast = not tile and _use_packed_schedule(q, qs, k, ks, v, cu_q, max_q, max_k, causal, scale)
    d = q.shape[-1]
    if fast and d == 128:
        return _tma_forward(q, qs, k, ks, v, cu_q, cu_k, max_q, scale, save_stats)
    q, k = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    _check_arch(q.device)
    out, maximum, inv = _forward_outputs(q, v, save_stats)
    batch = q.shape[0] if cu_q is None else cu_q.shape[0] - 1
    if fast:
        with torch.cuda.device(q.device.index):
            wrap_triton(packed_forward)[(triton.cdiv(max_q, 64), q.shape[1], batch)](
                q, qs, k, ks, v, out, maximum if save_stats else None, inv if save_stats else None,
                cu_q, cu_k, None, None, q.shape[1], k.shape[1], d, scale, 64, 64, None, None, None,
                CAUSAL=True, SQUARE_CODES=False, STAT_STRIDE=None,
                DENSE_Q=None, DENSE_K=None, QB=None, QT=None, QH=None, LSE=None, LONG_FIRST=False,
                OS=None, CORR=None, SQUARE_O=False, GQ=None, GK=None, num_stages=1,
            )
        return out, maximum, inv
    if q.numel() and batch:
        m = 64 if tile in (1, 3) else 32
        n = 64 if tile in (2, 3) else 32
        grid = (triton.cdiv(max_q, m), q.shape[-2], batch)
        with torch.cuda.device(q.device.index):
            wrap_triton(_forward)[grid](
                q, qs, k, ks, v, out, maximum if save_stats else None, inv if save_stats else None,
                cu_q, cu_k, scale, *_strides(q), *_strides(qs), *_strides(k), *_strides(ks),
                *_strides(v), *_strides(out), q.shape[-2] // k.shape[-2], q.shape[-1],
                max_q, max_k, causal, m, n,
            )
    return out, maximum, inv


@_forward_op.register_fake
def _forward_fake(q, qs, k, ks, v, cu_q, cu_k, max_q, max_k, causal, scale, save_stats, tile=0):
    return _forward_outputs(q, v, save_stats)


def _grad_outputs(q, k, v):
    return v.new_empty(q.shape), v.new_empty(k.shape), v.new_empty(v.shape)


@triton_op("rtx::qk_mxfp8_attention_backward", mutates_args={})
def _backward_op(
    q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor, dout: Tensor,
    maximum: Tensor, inv: Tensor, delta: Tensor, cu_q: Tensor | None, cu_k: Tensor | None,
    max_q: int, max_k: int, causal: bool, scale: float, backward_tile: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    q, k = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    _check_arch(q.device)
    dq, dk, dv = _grad_outputs(q, k, v)
    batch = q.shape[0] if cu_q is None else cu_q.shape[0] - 1
    m = 64 if backward_tile == 1 else 32
    n = 64 if backward_tile == 2 else 32
    interleave = backward_tile == 3
    for query_owner in (True, False):
        operand, bound = (q, max_q) if query_owner else (k, max_k)
        if operand.numel() and batch:
            grid = (triton.cdiv(bound, m if query_owner else n), operand.shape[-2], batch)
            if interleave:
                grid = grid[1], grid[2], grid[0]
            # Four Q heads share one KV owner. Its two FP32 accumulators
            # spill with the ordinary three-stage pipeline at D128.
            stages = 1 if interleave and not query_owner else 3
            with torch.cuda.device(q.device.index):
                wrap_triton(_backward)[grid](
                    q, qs, k, ks, v, dout, maximum, inv, delta, dq, dk, dv, cu_q, cu_k, scale,
                    *_strides(q), *_strides(qs), *_strides(k), *_strides(ks), *_strides(v),
                    *_strides(dout), *_strides(dq), *_strides(dk), q.shape[-2] // k.shape[-2],
                    q.shape[-1], max_q, max_k, causal, query_owner, m, n, interleave, num_stages=stages,
                )
    return dq, dk, dv


@_backward_op.register_fake
def _backward_fake(q, qs, k, ks, v, dout, maximum, inv, delta, cu_q, cu_k, max_q, max_k, causal, scale, backward_tile=0):
    return _grad_outputs(q, k, v)


@triton_op("rtx::qk_mxfp8_attention_packed_backward", mutates_args={})
def _packed_backward_op(
    q: Tensor, qs: Tensor, k: Tensor, ks: Tensor, v: Tensor | None, dout: Tensor | None, out: Tensor,
    maximum: Tensor, inv: Tensor, cu_q: Tensor, cu_k: Tensor, max_k: int, scale: float, max_q: int = -1, mx_dp: bool = False,
    inline_v: bool = False, do_payload: Tensor | None = None, do_scales: Tensor | None = None,
    do_square: bool = False, v_payload: Tensor | None = None, v_scales: Tensor | None = None,
    mx_ds: bool = False, mx_dv: bool = False, qk_square: bool = False, prepared_delta: Tensor | None = None,
    compact_kv: bool = False, match_delta: bool = False, directional_ds: bool = False,
    schedule: int = 0, half_dq: bool = False,
    projection_grad: Tensor | None = None, projection_weight: Tensor | None = None, causal: bool = True, plan: int = 0,
    out_scales: Tensor | None = None, out_corr: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    return _launch_packed_backward(
        q, qs, k, ks, v, dout, out, maximum, inv, cu_q, cu_k, max_k, scale, max_q, mx_dp,
        inline_v, do_payload, do_scales, do_square, v_payload, v_scales, mx_ds, mx_dv, qk_square,
        prepared_delta, compact_kv, match_delta, directional_ds, schedule, half_dq, projection_grad,
        projection_weight, causal, plan, out_scales=out_scales, out_corr=out_corr,
    )


def _launch_packed_backward(
    q, qs, k, ks, v, dout, out, maximum, inv, cu_q, cu_k, max_k, scale, max_q, mx_dp=False,
    inline_v=False, do_payload=None, do_scales=None, do_square=False, v_payload=None, v_scales=None,
    mx_ds=False, mx_dv=False, qk_square=False, prepared_delta=None, compact_kv=False,
    match_delta=False, directional_ds=False, schedule=0, half_dq=False, projection_grad=None,
    projection_weight=None, causal=True, plan=0, *, direct_dv=False, combined_kv=False, out_scales=None, out_corr=None,
    projection_state=None, gain_q=None, gain_k=None,
):
    if (gain_q is not None or gain_k is not None) and (schedule != PANELS or gain_k is None or match_delta):
        raise ValueError("gain correction requires the square panel schedule and a key gain")
    # The wide allocation is private to the combined backward op until Q/K
    # fill the other slices. No partially initialized buffer crosses dispatch.
    if (out_scales is not None or out_corr is not None) and (schedule != PANELS or out.shape != q.shape):
        raise ValueError("packed O requires the panel schedule and matching Q shape")
    if combined_kv and not direct_dv:
        raise ValueError("combined KV requires direct dV")
    if direct_dv and schedule != PANELS:
        raise ValueError("direct dV requires the panel schedule")
    q, k = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    h, d = q.shape[-2:]
    hk = k.shape[1]
    batch = cu_q.numel() - 1
    square_gqa64 = d == 64 and mx_dv and mx_ds and qk_square and do_square and v_payload is not None
    if compact_kv and not (square_gqa64 and mx_dp and hk > 0 and h == 4 * hk):
        raise ValueError("compact KV accumulation requires square MX operands and 4:1 GQA at head dim 64")
    if schedule not in range(len(SCHEDULES)):
        raise ValueError("unknown MX backward schedule")
    choice = panel_plan(plan, schedule, batch)
    encoder = schedule in PAIRED
    stat_shape = (h, q.size(0)) if encoder else out.shape[:-1]
    if encoder and any(x.shape != stat_shape or not x.is_contiguous() for x in (maximum, inv)):
        raise ValueError("paired schedules require contiguous [H,T] softmax statistics")
    if not causal and (match_delta or directional_ds or half_dq or not (mx_dp and mx_ds and mx_dv and do_square and qk_square
            and projected_layout(q, k, batch, max_q, max_k, independent=schedule == PANELS))):
        raise ValueError("bidirectional backward requires packed square attention with FP32 dQ")
    if schedule == ENCODER and (causal or h != hk or d != 64):
        raise ValueError("encoder schedule requires bidirectional attention")
    if schedule == PANELS:
        if not projected_layout(q, k, batch, max_q, max_k, independent=schedule == PANELS) or directional_ds:
            raise ValueError("panel schedule requires packed square attention")
        compact_kv = h != hk and not choice.partial_kv
    kv_score = schedule >= 4 and h == hk
    partial_gqa = ((schedule == 6 and d == 128) or choice.partial_kv) and h == 4 * hk
    if schedule >= 4 and (half_dq or not (compact_kv or kv_score or partial_gqa)):
        raise ValueError("layout schedules require FP32 dQ and a supported MHA or GQA reduction")
    if schedule == 4 and not kv_score:
        raise ValueError("KV-major MHA schedule requires equal head counts")
    if schedule and not (qk_square and mx_dp and mx_ds and mx_dv and do_square and v_payload is not None):
        raise ValueError("scale reuse requires all square MX operands")
    if directional_ds and not mx_ds:
        raise ValueError("directional encoding needs MX dS")
    if half_dq and (prepared_delta is None or not mx_ds):
        raise ValueError("experimental FP16 dQ requires prepared delta and MX dS")
    if projection_state is not None:
        if schedule != PANELS or projection_grad is not None or projection_weight is not None or match_delta:
            raise ValueError("precomputed projection state requires the standalone panel backward")
        do_payload, do_scales, prepared_delta, scratch = projection_state
        if (scratch.shape != q.shape or scratch.dtype != torch.float32 or scratch.device != q.device
                or not scratch.is_contiguous() or prepared_delta is None):
            raise ValueError("expected zeroed FP32 dQ and prepared delta")
    elif schedule in FUSED_ZERO:
        if (projection_grad is None or projection_weight is None or match_delta
                or prepared_delta is not None or do_payload is not None or do_scales is not None):
            raise ValueError("fused dQ initialization requires the projection inputs")
        from .kernels.qk_mxfp8_projection import dgrad_zero_dq
        do_payload, do_scales, prepared_delta, scratch = dgrad_zero_dq(
            projection_grad, projection_weight, out, cu_q, max_q, head_major=encoder,
            out_scales=out_scales, out_corr=out_corr,
        )
    if match_delta:
        if (not (mx_dp and mx_dv and do_square) or do_payload is None or v_payload is None
                or max_q < 1 or prepared_delta is not None):
            raise ValueError("matched delta requires packed dO and V without a prepared delta")
        delta = torch.empty_like(maximum)
        dq = torch.zeros_like(out, dtype=torch.float32)
    elif prepared_delta is None:
        if dout is None:
            raise ValueError("wide dO is required to compute delta")
        dq = torch.empty_like(out, dtype=torch.float32)
        delta = torch.empty_like(maximum)
    else:
        if (not (mx_dp and mx_dv and do_square) or do_payload is None
                or prepared_delta.dtype != torch.float32 or prepared_delta.shape != stat_shape
                or prepared_delta.device != out.device or not prepared_delta.is_contiguous()):
            raise ValueError("prepared delta requires packed dO for both dP and dV and contiguous FP32 statistics")
        dq = scratch if schedule in FUSED_ZERO else torch.zeros_like(out, dtype=torch.float16 if half_dq else torch.float32)
        delta = prepared_delta
    # Packed dP reads only V's payload and codes. K fixes the KV shape
    # and its dense gradients remain BF16 even with packed O.
    if v is None and v_payload is None:
        raise ValueError("provide dense or packed V for backward")
    # Combined projections reserve the last two groups for K and V. Keep
    # post-RoPE dK in the K slice until the paired prologue consumes it.
    dk = None if direct_dv else out.new_empty(k.shape, dtype=torch.bfloat16)
    dv_heads = (2 * hk if combined_kv else h + 2 * hk) if direct_dv else 0
    dv = out.new_empty((k.size(0), dv_heads, d) if direct_dv else k.shape, dtype=torch.bfloat16)
    if h == hk:
        partial_k, partial_v = dk, dv
        m, n, warps, stages = 16, 128, 8, 2
        if mx_dv or mx_ds:
            m, n, warps, stages = 32, 64, 4, 2
        grid = (batch * h * triton.cdiv(max_k, n),)
    else:
        if compact_kv:
            # Multiple query-head owners add to the same FP32 KV rows.
            shape = (k.shape[0], hk, d)
            partial_k = out.new_zeros(shape, dtype=torch.float32)
            partial_v = torch.zeros_like(partial_k)
        else:
            shape = (k.shape[0], h, d)
            partial_k = out.new_empty(shape, dtype=torch.float32)
            partial_v = torch.empty_like(partial_k)
        m, n, warps, stages = 32, 64, 4, 2
        if square_gqa64:
            # Cached square operands let one panel consume two query scale groups.
            m = 64
        grid = (batch * h, triton.cdiv(max_k, n), 1)
    with torch.cuda.device(q.device.index):
        v_operand = v
        if (do_payload is None) != (do_scales is None):
            raise ValueError("packed dO requires both its payload and scale codes")
        if do_square and (not mx_dv or do_payload is None):
            raise ValueError("square-packed dO requires an MX dV operand")
        if do_payload is not None and not (mx_dp or do_square):
            raise ValueError("feature-packed dO requires the MX dP recipe")
        if (v_payload is None) != (v_scales is None):
            raise ValueError("packed V requires both its payload and scale codes")
        if (inline_v or v_payload is not None) and not mx_dp:
            raise ValueError("inline or packed V requires the MX dP recipe")
        if inline_v and v_payload is not None:
            raise ValueError("inline V and prepacked V are mutually exclusive")
        if do_payload is not None:
            if (do_payload.shape != q.shape or do_scales.shape != qs.shape
                    or do_payload.dtype != torch.float8_e4m3fn or do_scales.dtype != torch.uint8
                    or not do_payload.is_contiguous() or not do_scales.is_contiguous()
                    or do_payload.device != q.device or do_scales.device != q.device):
                raise ValueError("invalid packed dO operand")
        vs = v_scales
        if v_payload is not None:
            if (v_payload.shape != k.shape or v_scales.shape != ks.shape
                    or v_payload.dtype != torch.float8_e4m3fn or v_scales.dtype != torch.uint8
                    or not v_payload.is_contiguous() or not v_scales.is_contiguous()
                    or v_payload.device != q.device or v_scales.device != q.device):
                raise ValueError("invalid packed V operand")
            v_operand = v_payload
        elif mx_dp and not inline_v:
            v_operand = torch.empty_like(v, dtype=torch.float8_e4m3fn)
            vs = torch.empty_like(ks)
            rows = v.numel() // d
            wrap_triton(pack_value_gradient_operand)[(triton.cdiv(rows, 16),)](
                v, v_operand, vs, rows, d, 16,
            )
        do_mx, dos = (do_payload, do_scales) if mx_dp else (None, None)
        pack_do = mx_dp and do_mx is None
        if pack_do:
            do_mx, dos = torch.empty_like(q), torch.empty_like(qs)
        do_dv = do_payload if do_square else None
        do_dvs = do_scales if do_square else None
        if mx_dv and not do_square:
            do_dv = torch.empty_like(q)
            do_dvs = qs.new_empty((q.shape[0] // 32 + batch, h, d // 32))
            query_bound = max_q if max_q >= 0 else q.shape[0]
            wrap_triton(prepare_token_gradients)[(triton.cdiv(query_bound, 32), batch * h)](
                out, dout, delta, dq, cu_q, do_dv, do_dvs,
                do_mx if pack_do else None, dos if pack_do else None, h, d, num_warps=4,
            )
        elif match_delta:
            wrap_triton(matched_delta)[(triton.cdiv(max_q, 32), h, batch)](
                q, qs, k, ks, v_operand, vs, do_mx, dos, maximum, inv, cu_q, cu_k, delta,
                h, hk, d, scale, 32, 64, num_warps=4, num_stages=2,
            )
        elif prepared_delta is None:
            wrap_triton(prepare_gradients)[(triton.cdiv(delta.numel(), 16),)](
                out, dout, delta, dq, delta.numel(), d, 16, do_mx if pack_do else None, dos if pack_do else None,
            )
        if schedule == 2 or (kv_score and max_k == 1024):
            stages = 3
        uniform = _uniform_mha(q, k, batch, max_q, max_k) or _long_uniform_mha(q, k, batch, max_q, max_k)
        if encoder:
            m, warps, stages = 32, (2 if d == 64 else 4), 2
            grid = (batch * h * triton.cdiv(max_k, n),)
            # The offset-free kernel uses the same stride for both streams.
            same_extent = max_q == max_k and q.size(0) == k.size(0)
            uniform = same_extent and uniform_panels(q.size(0), batch, max_q) and not choice.offsets
            if uniform and causal and h == hk and d == 128 and max_k <= 512:
                stages = 3
        group = choice.group
        if choice.local_dkv:
            # A one- or two-sequence group also covers B=1/2 and odd batches.
            # Equality with the total capacity proves full rows on every replay.
            group = 2 if batch % 2 == 0 else 1
            uniform = same_extent and q.size(0) == batch * max_q and max_q % n == 0
        stagger = encoder and not uniform and not causal and max_k > 2048
        wrap_triton(packed_backward)[grid](
            q, qs, k, ks, v_operand, dout, maximum, inv, delta, dq, partial_k, partial_v, cu_q, cu_k,
            h, hk, d, scale, m, n, batch, max_k if uniform else 0,
            vs, do_mx, dos, do_dv, do_dvs, do_square, MX_DS=mx_ds, QK_SQUARE=qk_square, COMPACT_KV=compact_kv,
            DIRECTIONAL=directional_ds, ALTERNATE=stagger or schedule == 3 or (kv_score and max_k == 8192),
            GQ=gain_q, GK=gain_k, KV_SCORE=kv_score, REUSE_CODES=schedule != 0, HALF_DQ=half_dq,
            CAUSAL=causal, ENCODER=encoder, MAX_K=max_k if encoder else 0,
            STAT_STRIDE=q.size(0) if encoder else None,
            DV_HEADS=dv_heads if h == hk else 0, LOCAL_DKV=choice.local_dkv, GROUP_SEQS=group, FLIP_DV=choice.flip_dv, FLIP_ORDER=choice.flip_order,
            num_warps=warps, num_stages=stages,
        )
        if h != hk:
            rows = k.shape[0] * hk
            wrap_triton(reduce_kv)[(triton.cdiv(rows, 16),)](
                partial_k, partial_v, dk, dv, rows, 1 if compact_kv else h // hk, d, 16, dv_heads,
            )
        if half_dq:
            restored = torch.empty_like(out)
            wrap_triton(restore_half_dq)[(triton.cdiv(dq.numel(), 512),)](
                dq, restored, dq.numel(), 512,
            )
            return restored, dk, dv
    return (dq if schedule in WIDE_DQ else dq.to(out.dtype)), dk, dv


@_packed_backward_op.register_fake
def _packed_backward_fake(q, qs, k, ks, v, dout, out, maximum, inv, cu_q, cu_k, max_k, scale, max_q=-1, mx_dp=False,
                          inline_v=False, do_payload=None, do_scales=None, do_square=False, v_payload=None,
                          v_scales=None, mx_ds=False, mx_dv=False, qk_square=False, prepared_delta=None,
                          compact_kv=False, match_delta=False, directional_ds=False, schedule=0, half_dq=False,
                          projection_grad=None, projection_weight=None, causal=True, plan=0, out_scales=None, out_corr=None):
    dtype = torch.float32 if schedule in WIDE_DQ else out.dtype
    return (out.new_empty(q.shape, dtype=dtype), out.new_empty(k.shape, dtype=torch.bfloat16),
            out.new_empty(k.shape, dtype=torch.bfloat16))


class _PackedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, tile, backward_tile):
        packed = _buffers(q, k)
        out, maximum, inv = _forward_op(*packed, v, cu_q, cu_k, max_q, max_k, causal, scale, True, tile)
        ctx.backward_tile = backward_tile
        ctx.save_for_backward(*packed, v, out, maximum, inv, cu_q, cu_k)
        ctx.options = (max_q, max_k, causal, scale)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        q, qs, k, ks, v, out, maximum, inv, cu_q, cu_k = ctx.saved_tensors
        max_q, max_k, causal, scale = ctx.options
        if (not ctx.backward_tile and dout.is_contiguous() and not torch.are_deterministic_algorithms_enabled()
                and _use_packed_schedule(q, qs, k, ks, v, cu_q, max_q, max_k, causal, scale)):
            dq, dk, dv = _packed_backward_op(q, qs, k, ks, v, dout, out, maximum, inv,
                                             cu_q, cu_k, max_k, scale, max_q)
        else:
            delta = (out.float() * dout.float()).sum(dim=-1)
            dq, dk, dv = _backward_op(q, qs, k, ks, v, dout, maximum, inv, delta, cu_q, cu_k, *ctx.options, ctx.backward_tile)
        return dq, dk, dv, None, None, None, None, None, None, None, None


@torch.compiler.allow_in_graph
def packed_attention(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, tile=0, backward_tile=0):
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _PackedAttention.apply(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, tile, backward_tile)
    return _forward_op(*_buffers(q, k), v, cu_q, cu_k,
                       max_q, max_k, causal, scale, False, tile)[0]
