"""Packed MXFP8 self-attention with a bias-free output projection on SM120."""
import math

import torch
import torch.nn.functional as F

from ._qk_mxfp8_schedule import ENCODER, FUSED_ZERO, PAIRED, PANELS, SCHEDULES, WIDE_DQ, panel_plan
from . import _qk_mxfp8_attention as mx
from .kernels.qk_mxfp8_output import output_linear, restore_output
from .kernels.qk_mxfp8_projection import output_projection_dgrad, packed_output_projection_dgrad


def _project_output(out, weight, residual, scales=None, corr=None):
    if scales is None and residual is None:
        return F.linear(out.flatten(1), weight)
    return output_linear(out, scales, corr, weight, False, residual)


def _backward_output(out, refinement, restore):
    if not refinement:
        return out, None, None
    if restore and len(refinement) == 1:
        return restore_output(out, refinement[0]), None, None
    return out, refinement[0], refinement[1] if len(refinement) == 2 else None


def _project_dw(out, scales, corr, dy):
    if scales is None:
        return dy.T @ out.flatten(1)
    return output_linear(out, scales, corr, dy, True)


class _ProjectedAttention(torch.autograd.Function):
    """Private experimental composition allows both dO representations to cross the GEMM boundary."""

    @staticmethod
    def forward(ctx, q, k, v, weight, cu_q, cu_k, max_q, max_k, mx_dp, inline_v, producer, mx_pv, mx_dv, mx_ds, qk_square, compact_kv=False, directional_ds=False, schedule=0, half_dq=False, causal=True, plan=0, pack_o="bf16", residual=None):
        if (q.ndim != 3 or k.shape != v.shape or k.ndim != 3 or q.shape[-1] != k.shape[-1]
                or q.dtype != (torch.float32 if schedule in WIDE_DQ else torch.bfloat16)
                or any(t.dtype != torch.bfloat16 or t.device != q.device for t in (k, v))):
            raise ValueError("expected colocated packed THD operands with BF16 logical dtype")
        if (cu_q.shape != cu_k.shape or any(c.ndim != 1 or c.dtype != torch.int32
                or c.device != q.device or not c.is_contiguous() for c in (cu_q, cu_k))):
            raise ValueError("expected matching contiguous int32 offset vectors on the query device")
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("projected MX dP uses atomic dQ accumulation")
        if (weight.ndim != 2 or weight.shape[1] != q.shape[-2] * q.shape[-1]
                or weight.device != v.device or weight.dtype != torch.bfloat16 or not weight.is_contiguous()):
            raise ValueError("expected contiguous BF16 output-projection weight [output width, heads * head dim]")
        packed = mx._buffers(q, k)
        scale = 1 / math.sqrt(q.shape[-1])
        batch = cu_q.numel() - 1
        long_uniform = mx._long_uniform_mha(q, k, batch, max_q, max_k)
        checkpoint_shape = (batch == 16 and max_q == max_k == 512
                            and q.shape == k.shape == (batch * max_q, 12, 64))
        supplemental = ((long_uniform or checkpoint_shape) and v.is_cuda
                        and torch.cuda.get_device_properties(v.device).multi_processor_count == 170
                        and all(t.is_contiguous() for t in (*packed, v)))
        decoded = mx_pv and mx_dv and mx_ds and qk_square and producer == "decoded"
        supported = mx.projected_layout(q, k, batch, max_q, max_k, independent=schedule == PANELS)
        choice = panel_plan(plan, schedule, batch)
        if schedule == PANELS and (not decoded or directional_ds or not supported):
            raise ValueError("panel schedule requires the packed decoded square recipe")
        if not causal or (decoded and supported):
            if schedule == ENCODER and (q.shape != k.shape or q.shape[1:] != (8, 64)):
                raise ValueError("encoder schedule requires MHA64 with eight heads")
            if not supported or not v.is_cuda or not all(t.is_contiguous() for t in (*packed, v)):
                raise ValueError("expected a supported packed projection layout")
        elif not supplemental and not mx._use_packed_schedule(*packed, v, cu_q, max_q, max_k, True, scale):
            raise ValueError("the experiment requires the native packed attention schedule")
        ctx.mx_backward = pack_o.startswith("mx_")
        pack_o = pack_o.removeprefix("mx_")
        ctx.square = pack_o == "square"
        v_payload = v_scales = None
        refinement = ()
        if mx_pv:
            from ._qk_mxfp8_pv import mx_pv_forward, pack_mx_pv_value
            v_payload, v_scales = pack_mx_pv_value(v, cu_k, max_k)
            results = mx_pv_forward(
                *packed, v, cu_q, cu_k, max_q, max_k, scale, packed_v=(v_payload, v_scales),
                causal=causal, paired=schedule in PAIRED, rows=choice.rows, stages=choice.stages,
                long_first=choice.long_first, output_storage=pack_o,
            )
            out, maximum, inv = results[:3]
            refinement = results[3:]
        elif long_uniform:
            out, maximum, inv = mx._tma_forward(*packed, v, cu_q, cu_k, max_q, scale, True)
        else:
            out, maximum, inv = mx._forward_op(*packed, v, cu_q, cu_k, max_q, max_k, True, scale, True)
        # Retaining a BF16 V view can pin the entire input QKV allocation.
        ctx.save_for_backward(*packed, v if v_payload is None else None, weight, out, maximum, inv,
                              cu_q, cu_k, v_payload, v_scales, *refinement)
        ctx.restore_o = choice.restore_o and ctx.needs_input_grad[3]
        ctx.plan = plan
        ctx.causal = causal
        ctx.options = max_q, max_k, scale, mx_dp, inline_v, producer, mx_dv, mx_ds, qk_square, compact_kv, directional_ds, schedule, half_dq
        return _project_output(out, weight, residual, *refinement)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        (q, qs, k, ks, v, weight, out, maximum, inv, cu_q, cu_k, v_payload, v_scales,
         *refinement) = ctx.saved_tensors
        out, out_scales, out_corr = _backward_output(out, refinement, ctx.restore_o)
        max_q, max_k, scale, mx_dp, inline_v, producer, mx_dv, mx_ds, qk_square, compact_kv, directional_ds, schedule, half_dq = ctx.options
        dy = dy.contiguous()
        if ctx.mx_backward:
            from ._qk_mxfp8_output_backward import mx_backward
            dw, dq, dk, dv = mx_backward(
                dy, weight, out, out_scales, maximum, inv, cu_q, cu_k, q, qs, k, ks,
                v_payload.view(torch.uint8), v_scales, max_q, max_k, ctx.causal, ctx.plan,
                ctx.square, ctx.needs_input_grad[3], [],
            )
            skip = dy if ctx.needs_input_grad[-1] else None
            grads = (dq, dk, dv, dw if ctx.needs_input_grad[3] else None)
            return grads + (None,) * (len(ctx.needs_input_grad) - 5) + (skip,)
        payload = scales = None
        delta = None
        if schedule in FUSED_ZERO:
            # dO and dQ scratch are produced together inside packed backward.
            do = None
        elif producer in ("delta", "decoded", "matched"):
            from .kernels.qk_mxfp8_projection import packed_output_projection_dgrad_delta
            if producer == "matched":
                from .kernels.qk_mxfp8_projection import projection_operand_only
                payload, scales = projection_operand_only(dy, weight, q.shape[-1], cu_q, max_q)
            else:
                payload, scales, delta = packed_output_projection_dgrad_delta(
                    dy, weight, out, q.shape[-1], cu_q, max_q, producer == "decoded",
                )
            do = None
        elif producer == "packed":
            do, payload, scales = packed_output_projection_dgrad(
                dy, weight, q.shape[-1], cu_q if mx_dv else None, max_q if mx_dv else 0,
            )
        elif producer == "control":
            do, _, _ = output_projection_dgrad(dy, weight, q.shape[-1], pack=False)
        else:
            do = (dy @ weight).view_as(out)
        dw = _project_dw(out, out_scales, out_corr, dy) if ctx.needs_input_grad[3] else None
        dq, dk, dv = mx._packed_backward_op(
            q, qs, k, ks, v, do, out, maximum, inv, cu_q, cu_k, max_k, scale, max_q,
            mx_dp=mx_dp, inline_v=inline_v and v_payload is None, do_payload=payload, do_scales=scales,
            v_payload=v_payload, v_scales=v_scales, do_square=mx_dv, mx_dv=mx_dv, mx_ds=mx_ds, qk_square=qk_square,
            prepared_delta=delta, compact_kv=compact_kv, match_delta=producer == "matched",
            directional_ds=directional_ds, schedule=schedule, half_dq=half_dq, causal=ctx.causal, plan=ctx.plan,
            projection_grad=dy if schedule in FUSED_ZERO else None,
            projection_weight=weight if schedule in FUSED_ZERO else None,
            out_scales=out_scales, out_corr=out_corr,
        )
        skip = dy if ctx.needs_input_grad[-1] else None
        return (dq, dk, dv, dw) + (None,) * (len(ctx.needs_input_grad) - 5) + (skip,)


@torch.compiler.allow_in_graph
def projected_attention(q, k, v, weight, cu_q, cu_k, max_q, max_k, *, mx_pv=False, mx_dv=False, mx_ds=False, qk_square=False, fused_delta=False, compact_kv=False,
                        correction="saved", directional_ds=False, schedule=0, half_dq=False, causal=True, plan=0, pack_o="bf16", residual=None):
    """Return projected output for the experimental packed THD training schedules.

    Q/K come from the MXFP8 prologue. V and the linear weight are BF16.
    The opt-in MX products use fixed-scale P for PV/dV and square-scaled dS
    for dQ/dK. The private training path computes first-order gradients only.
    Pass the same schedule to square_prologue. Use matching batches, including
    any empty padding slots. Schedule 8 supports 8:8 or
    8:2 heads of width 64 or 128 with either mask. It accumulates shared
    GQA gradients in compact FP32 buffers. Schedules 5 through 8 carry
    FP32 dQ through autograd for rounding inside the prologue backward.
    half_dq is a diagnostic with fixed scale 512. It may overflow and is
    excluded from the schedule search. Keep FP32 for training.
    """
    if schedule == ENCODER and causal:
        raise ValueError("encoder schedule requires causal=False")
    if not causal and (not (mx_pv and mx_dv and mx_ds and qk_square and fused_delta and correction == "decoded")
                       or half_dq or directional_ds):
        raise ValueError("bidirectional projection requires decoded square attention with FP32 dQ")
    if schedule in WIDE_DQ and (not (mx_ds and qk_square and fused_delta and correction == "decoded") or half_dq):
        raise ValueError("wide dQ schedules require the decoded square recipe with FP32 dQ")
    if half_dq and not (mx_ds and fused_delta and correction == "decoded"):
        raise ValueError("experimental FP16 dQ requires decoded correction and MX dS")
    if fused_delta and not mx_dv:
        raise ValueError("the fused delta producer requires MX dV")
    if correction not in ("saved", "decoded", "matched"):
        raise ValueError("unknown softmax correction")
    if correction != "saved" and not (mx_dv and mx_pv and fused_delta):
        raise ValueError("decoded or matched correction requires fused dO and square V")
    if directional_ds and not mx_ds:
        raise ValueError("directional encoding needs MX dS")
    producer = ("delta" if correction == "saved" else correction) if fused_delta else "packed"
    if pack_o != "bf16" and schedule != PANELS:
        raise ValueError("packed O requires the panel schedule")
    return _ProjectedAttention.apply(q, k, v, weight, cu_q, cu_k, max_q, max_k, True, True, producer,
                                     mx_pv, mx_dv, mx_ds, qk_square, compact_kv, directional_ds, schedule, half_dq, causal, plan, pack_o, residual)


def packed_projected_attention(layer, q, k, v, weight, sin, cos, cu, bound, *, causal=False, schedule=PANELS):
    """Run packed self-attention from BF16 inputs through the output projection.

    The RMSNormRoPEScale layer owns affine and log gain. Use initial_scale=1
    for ordinary 1/sqrt(D) scoring. Supply one contiguous int32 cumulative
    offset vector, starting at zero and ending at T. Repeated offsets are
    allowed. The bound must cover every sequence on every graph replay.
    The caller owns metadata validity, as in rtx.flash_attention.
    """
    if layer.output_format != "mxfp8":
        raise ValueError("expected an MXFP8 prologue")
    if layer.backward_state not in ("input", "output"):
        raise ValueError("square MXFP8 attention requires backward_state='input' or 'output'")
    if type(causal) is not bool or type(bound) is not int:
        raise TypeError("causal and bound must be host bool and int values")
    if (cu.ndim != 1 or cu.dtype != torch.int32 or not cu.is_contiguous()
            or not mx.projected_layout(q, k, cu.numel() - 1, bound, bound)):
        raise ValueError("invalid packed attention shape, offsets or sequence bound")
    if (weight.ndim != 2 or not weight.size(0) or weight.size(1) != 8 * q.size(2)
            or sin.shape != (q.size(0), q.size(2) // 2) or cos.shape != sin.shape):
        raise ValueError("expected weight [O,8*D] and compact sin/cos [T,D/2]")
    if any(t.device != q.device or not t.is_contiguous() for t in
           (cu, sin, cos, layer.rmsnorm_weight, layer.scales)):
        raise ValueError("expected contiguous offsets, RoPE and parameters on the query device")
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("projected MXFP8 attention uses atomic gradient accumulation")
    with torch.autocast("cuda", enabled=False):
        return _projected_qkv(q, k, v, weight, layer.rmsnorm_weight, layer.scales, sin, cos,
                              cu, bound, eps=layer.eps, state=layer.backward_state,
                              tuning_policy=layer.tuning_policy, causal=causal, schedule=schedule)


def _projected_qkv(q, k, v, weight, affine, log_gain, sin, cos, cu, bound, *,
                   eps, state, tuning_policy, causal, schedule, plan=0, pack_o="bf16", residual=None, kv=None):
    from ._qk_mxfp8_square import square_qk

    if type(schedule) is not int or schedule not in range(len(SCHEDULES)):
        raise ValueError("unknown projected attention schedule")
    if affine is not None and (log_gain.shape != (8, 1, 1) or affine.shape != (2, 1, q.size(2))):
        raise ValueError("expected an eight-head MXFP8 layer and matching packed self-attention")
    if schedule == ENCODER and (causal or k.shape != q.shape or q.size(-1) != 64):
        raise ValueError("encoder schedule requires bidirectional MHA64")
    if k.size(1) != q.size(1) and (schedule == 4 or (schedule == 5 and q.size(-1) == 128)):
        raise ValueError("unsupported GQA schedule")
    if kv is not None and schedule != PANELS:
        raise ValueError("independent packs require the panel schedule")
    cu_k, bound_k = kv[2:] if kv is not None else (cu, bound)
    if (not q.is_cuda or k.shape != v.shape or any(
            t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
            for t in (q, k, v, weight))):
        raise ValueError("expected contiguous colocated CUDA BF16 inputs and weight")
    if any(t is not None and t.dtype != torch.float32 for t in (sin, cos, affine, log_gain)):
        raise ValueError("expected FP32 position tables, affine and gain")

    if affine is None:
        from ._qk_mxfp8_square import unnormalized_qk
        qm, km = unnormalized_qk(q, k, log_gain, sin, cos, cu, bound, state, kv=kv)
    else:
        qm, km = square_qk(q, k, affine, log_gain, sin, cos, cu, bound, eps=eps,
                           state=state, tuning_policy=tuning_policy, schedule=schedule, kv=kv)
    return projected_attention(
        qm, km, v, weight, cu, cu_k, bound, bound_k, causal=causal, schedule=schedule, plan=plan, pack_o=pack_o, residual=residual,
        mx_pv=True, mx_dv=True, mx_ds=True, qk_square=True, fused_delta=True,
        correction="decoded", compact_kv=k.size(1) == 2 and q.size(2) == 64,
    )
