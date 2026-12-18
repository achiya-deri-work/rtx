"""Projection and attention share a private dQ allocation until the atomic updates finish."""
import math

import torch
from torch import Tensor
from torch.library import triton_op

from ._qk_mxfp8_schedule import PANELS, panel_plan, supports_panels


@triton_op("rtx::mxfp8_projected_backward", mutates_args={})
def mx_backward(
    dy: Tensor, weight: Tensor, out: Tensor, os: Tensor, maximum: Tensor, inv: Tensor,
    cu_q: Tensor, cu_k: Tensor, q: Tensor, qs: Tensor, k: Tensor, ks: Tensor,
    v: Tensor, vs: Tensor, bound_q: int, bound_k: int, causal: bool, plan: int,
    square: bool, need_dw: bool, prologue: list[Tensor],
) -> list[Tensor]:
    from ._qk_mxfp8_attention import _launch_packed_backward
    from ._qk_mxfp8_encoder import _launch
    from .kernels.qk_mxfp8_output_backward import projection_vjp

    batch = cu_q.numel() - 1
    if (q.ndim != 3 or k.ndim != 3 or k.size(2) != q.size(2)
            or not supports_panels(q.size(1), k.size(1), q.size(2), batch, bound_q, q.size(0))
            or not supports_panels(q.size(1), k.size(1), k.size(2), batch, bound_k, k.size(0))
            or maximum.shape != (8, q.size(0)) or inv.shape != maximum.shape
            or maximum.dtype != torch.float32 or inv.dtype != torch.float32
            or len(prologue) not in (0, 6, 8) or out.shape != q.shape or k.shape != v.shape
            or cu_k.shape != cu_q.shape or cu_k.dtype != torch.int32
            or qs.shape != os.shape or ks.shape != (*k.shape[:2], k.size(2)//32) or vs.shape != ks.shape
            or any(t.dtype != torch.uint8 for t in (q, qs, k, ks, v, vs))
            or any(t.device != out.device or not t.is_contiguous()
                   for t in (q, qs, k, ks, v, vs, cu_k, maximum, inv))):
        raise ValueError("invalid packed attention state")
    cross = len(prologue) == 8
    variant = panel_plan(plan, PANELS, cu_q.numel()-1).projection_tile
    with torch.cuda.device(out.device):
        state, dw = projection_vjp(dy, weight, out, os, cu_q, square, variant, need_dw)
        dq, dk, dv = _launch_packed_backward(
            q, qs, k, ks, None, None, out, maximum, inv, cu_q, cu_k, bound_k, 1 / math.sqrt(q.size(-1)), bound_q,
            mx_dp=True, do_square=True, v_payload=v.view(torch.float8_e4m3fn), v_scales=vs,
            mx_ds=True, mx_dv=True, qk_square=True, schedule=PANELS, causal=causal, plan=plan,
            direct_dv=bool(prologue), combined_kv=cross, projection_state=state, out_scales=os,
        )
        if not prologue:
            return [dw, dq, dk, dv]
        w, gain, sin, cos, qr, kr, *tables = prologue
        args = (dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr)
        if cross:
            dx, dkv, da, dg = _launch(*args, sin_k=tables[0], cos_k=tables[1], dkv=dv)
            return [dw, dx, dkv, da, dg]
        _, _, da, dg = _launch(*args, dqkv=dv)
        return [dw, dv, da, dg]


@mx_backward.register_fake
def _fake(dy, weight, out, os, maximum, inv, cu_q, cu_k, q, qs, k, ks,
          v, vs, bound_q, bound_k, causal, plan, square, need_dw, prologue):
    dw = torch.empty_like(weight) if need_dw else weight.new_empty(0)
    if not prologue:
        return [dw, q.new_empty(q.shape, dtype=torch.float32), dy.new_empty(k.shape), dy.new_empty(k.shape)]
    affine = [torch.empty_like(t) for t in prologue[:2]]
    if len(prologue) == 8:
        return [dw, dy.new_empty(q.shape), dy.new_empty((k.size(0), 2*k.size(1), k.size(2))), *affine]
    return [dw, dy.new_empty((q.size(0), 8+2*k.size(1), q.size(2))), *affine]
