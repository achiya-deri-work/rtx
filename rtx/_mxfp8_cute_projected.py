"""CuTe packed self- and cross-attention with the projected training epilogue."""

import torch
from torch import Tensor
from torch.library import custom_op

from . import _mxfp8_cute as mx
from ._qk_mxfp8_projected import _backward_output, _project_dw, _project_output
from .kernels.qk_mxfp8_projection import dgrad_zero_dq, packed_output_dw_dgrad


def _cross_inverse(dq, dk, tables, state, schedule, combined):
    # One grid with independent row counts keeps both scales and parameter partials proportional
    # to the true token counts, including very asymmetric memory lengths.
    w, g, s, c, sk, ck = tables
    q, qs, k, ks = state[3:7]
    qr, kr = state[-2:]
    t, h, d = q.shape
    tk, hk, _ = k.shape
    rows, unroll, _ = mx.ROWS[schedule]
    nq, nk = (t + rows - 1) // rows, (tk + rows - 1) // rows
    partial = w.new_empty((nq * h + nk * hk, d))
    dxq = torch.empty_like(dq, dtype=torch.bfloat16)
    op = mx.Inverse(hk, d, rows, hq=h, unroll=unroll, cross=True, combined=combined)
    mx.launch(
        op,
        t,
        tk,
        1,
        dq,
        dk,
        w,
        g,
        s,
        c,
        q,
        qs,
        qr,
        k,
        ks,
        kr,
        dxq,
        dk,
        partial[: nq * h],
        sk,
        ck,
        partial[nq * h :],
    )
    return dxq, dk, partial


@custom_op("rtx::cute_projected_backward", mutates_args={"scratch"}, device_types="cuda")
def _backward(
    y: Tensor,
    ys: Tensor,
    delta: Tensor,
    scratch: Tensor,
    cu: Tensor,
    saved: list[Tensor],
    tables: list[Tensor],
    bound: int,
    causal: bool,
    schedule: list[int],
    combined: bool,
    cu_k: Tensor | None = None,
    bound_k: int = 0,
    left: int = -1,
    right: int = -1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # O is dead after the projection derivative. Excluding it here lets
    # Inductor reclaim its storage before allocating the projected gradients.
    state = [None, *saved]
    plan = mx._check_backward(
        scratch, cu, state, tables, bound, 0, schedule, prepared=True, cu_k=cu_k, bound_k=bound_k
    )
    if not plan.backward or not plan.inverse or not tables:
        raise ValueError("expected a native projected training plan and RMSNorm tables")
    if (
        y.shape != scratch.shape
        or y.dtype != torch.uint8
        or ys.shape != state[4].shape
        or ys.dtype != torch.uint8
        or delta.shape != state[1].shape
        or delta.dtype != torch.float32
        or any(x.device != scratch.device or not x.is_contiguous() for x in (scratch, y, ys, delta))
    ):
        raise ValueError("invalid projected gradient operands")
    with torch.cuda.device(scratch.device):
        prepared = (y, ys, delta, scratch)
        dq, dk, dv = mx._grad(
            None,
            cu,
            state,
            bound,
            0,
            causal,
            plan,
            prepared=prepared,
            combined=combined,
            cu_k=cu_k,
            bound_k=bound_k,
            window=(left, right),
        )
        if cu_k is not None:
            dxq, dxk, partial = _cross_inverse(dq, dk, tables, state, plan.inverse, combined)
        else:
            dxq, dxk, partial = mx._inverse(
                dq, dk, tables, state, plan.inverse, combined=combined, projected=True
            )
        if combined:
            if cu_k is None:
                dxk = dxq.new_empty(0)
            dv = dxq.new_empty(0)
        return dxq, dxk, dv, partial


@_backward.register_fake
def _fake(y, ys, delta, scratch, cu, saved, tables, bound, causal, schedule, combined, cu_k=None, bound_k=0, left=-1, right=-1):
    t, hk, d = saved[4].shape
    rows = mx.ROWS[schedule[-1]].rows
    if cu_k is not None:
        tq, h, _ = scratch.shape
        partial = scratch.new_empty((((tq + rows - 1) // rows) * h + ((t + rows - 1) // rows) * hk, d))
        if combined:
            joint = scratch.new_empty((t, 2 * hk, d), dtype=torch.bfloat16)
            return scratch.new_empty(scratch.shape, dtype=torch.bfloat16), joint, joint.new_empty(0), partial
        return *(scratch.new_empty(x.shape, dtype=torch.bfloat16) for x in saved[2:8:2]), partial
    partial = scratch.new_empty(((t + rows - 1) // rows, scratch.size(1) + hk, d))
    if combined:
        joint = scratch.new_empty((t, scratch.size(1) + 2 * hk, d), dtype=torch.bfloat16)
        return joint, joint.new_empty(0), joint.new_empty(0), partial
    return *(scratch.new_empty(x.shape, dtype=torch.bfloat16) for x in saved[2:8:2]), partial


class _Projected(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        weight,
        w,
        gain,
        sin,
        cos,
        cu,
        bound,
        causal,
        eps,
        residual,
        schedule,
        cu_k,
        bound_k,
        sin_k,
        cos_k,
        window,
    ):
        ctx.window = window
        ctx.combined = v is None
        ctx.cross = cu_k is not None
        if ctx.combined and ctx.cross:
            k, v = k.chunk(2, dim=1)
        elif ctx.combined:
            hq = gain.size(0)
            hk = (q.size(1) - hq) // 2
            q, k, v = q.split((hq, hk, hk), dim=1)
        d = q.size(2)
        plan = mx.native_plan(
            d, hq=q.size(1), hk=k.size(1), causal=causal, bound=max(bound, bound_k),
            batch=cu.numel() - 1, ragged_stats=not ctx.cross, window=window,
        )
        if not mx.BWD[plan.backward].ragged_stats:
            plan = plan._replace(inverse=2)
        # The sparse training recipe budgets a temporary FP32 dW in addition
        # to dense O. Existing three-field plans only budget the latter.
        forward_schedule, packed_output, restore = schedule[:3]
        ctx.fp32_dw = len(schedule) >= 4 and schedule[3]
        if len(schedule) == 5 and schedule[4]:
            plan = plan._replace(backward=schedule[4])
        ctx.packed_output = packed_output
        ctx.restore = restore and ctx.needs_input_grad[3]
        if forward_schedule:
            plan = plan._replace(forward=forward_schedule)
        tables = [w, gain, sin, cos]
        if ctx.cross:
            tables.extend((sin_k, cos_k))
        state = mx._forward(
            q, k, v, cu, bound, 0, causal, tables, eps, list(plan), cu_k, bound_k, packed_output, *window
        )
        ctx.options = bound, causal, list(plan)
        ctx.bound_k = bound_k
        scales = state.pop(3) if packed_output else None
        ctx.save_for_backward(weight, cu, cu_k, scales, *tables, *state)
        return _project_output(state[0], weight, residual, scales)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        dy = dy.contiguous()
        weight, cu, cu_k, scales, *saved = ctx.saved_tensors
        n = 6 if ctx.cross else 4
        tables, state = saved[:n], saved[n:]
        out, codes, _ = _backward_output(state[0], (scales,) if ctx.packed_output else (), ctx.restore)
        if codes is not None and ctx.needs_input_grad[3]:
            dweight, y, ys, delta, scratch = packed_output_dw_dgrad(
                dy, weight, out, codes, cu, ctx.options[0]
            )
        else:
            if ctx.fp32_dw and ctx.restore and ctx.packed_output:
                # FP32 output prevents reduced-precision split-K in the BF16 GEMM.
                # Share the restored O with the delta kernel and round dW once.
                dweight = torch.mm(dy.T, out.flatten(1), out_dtype=torch.float32).bfloat16()
            else:
                dweight = _project_dw(out, codes, None, dy) if ctx.needs_input_grad[3] else None
            y, ys, delta, scratch = dgrad_zero_dq(
                dy, weight, out, cu, ctx.options[0], head_major=True, out_scales=codes
            )
        # Match the byte ABI used for the saved Q/K/V payloads.
        grads = _backward(
            y.view(torch.uint8),
            ys,
            delta,
            scratch,
            cu,
            state[1:],
            tables,
            *ctx.options,
            ctx.combined,
            cu_k,
            ctx.bound_k,
            *ctx.window,
        )
        # Let Inductor schedule the small FP32 reductions once dQ is dead.
        w, gain = tables[:2]
        h, hk = state[3].size(1), state[5].size(1)
        if ctx.cross:
            rows = mx.ROWS[ctx.options[2][-1]].rows
            offset = ((dy.size(0) + rows - 1) // rows) * h
            deq = grads[-1][:offset].view(-1, h, w.size(-1)).sum(0)
            dek = grads[-1][offset:].view(-1, hk, w.size(-1)).sum(0)
        else:
            deq, dek = grads[-1].sum(0).split((h, hk))
        scaled = deq * gain.flatten().exp()[:, None]
        dw = torch.stack((scaled.sum(0), dek.sum(0))).view_as(w)
        dg = (scaled * w[0]).sum(1).view_as(gain)
        if ctx.combined:
            dq = grads[0]
            dk = grads[1] if ctx.cross else None
            dv = None
        else:
            dq, dk, dv = grads[:3]
        skip = dy if ctx.needs_input_grad[12] else None
        return (dq, dk, dv, dweight, dw, dg) + (None,) * 6 + (skip, None, None, None, None, None, None)


@torch.compiler.allow_in_graph
def projected_cute(*args, window=(-1, -1)):
    return _Projected.apply(*args, window)
