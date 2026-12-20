"""Experimental D768 residual training boundary for the sparse encoder."""

import torch
from torch import Tensor


@torch.library.custom_op(
    "rtx::rms_residual_backward", mutates_args=(), device_types="cuda"
)
def _backward(
    x: Tensor,
    weight: Tensor,
    inv: Tensor,
    dy: Tensor,
    skip: Tensor,
    branch: bool,
    rows: int,
    warps: int,
) -> tuple[Tensor, Tensor, Tensor]:
    from .runtime import load_kernel_symbol

    if (
        x.ndim != 2
        or x.size(1) != 768
        or not x.numel()
        or x.numel() >= 2**31
        or rows not in (1, 2, 4, 8, 16)
        or warps not in (1, 2, 4, 8)
        or x.size(0) % (rows * warps)
        or weight.shape != (768,)
        or inv.numel() != x.size(0)
        or any(t.shape != x.shape or t.dtype != torch.bfloat16 for t in (x, dy, skip))
        or inv.dtype != torch.float32
        or weight.dtype != torch.float32
        or any(
            t.device != x.device or not t.is_contiguous()
            for t in (weight, inv, x, dy, skip)
        )
    ):
        raise ValueError("Expected aligned D768 BF16 rows with FP32 gain and inverse")
    op = load_kernel_symbol("rms_residual", "ResidualGrad")(rows, warps)
    launch = load_kernel_symbol("mxfp8_saved", "launch")
    outputs = _fake(x, weight, inv, dy, skip, branch, rows, warps)
    aligned = [
        a if a.data_ptr() % (4 * a.element_size()) == 0 else a.clone()
        for a in (x, weight, inv, dy, skip)
    ]
    launch(op, x.size(0), 768, *aligned, *outputs)
    return outputs


@_backward.register_fake
def _fake(x, weight, inv, dy, skip, branch, rows, warps):
    return (
        torch.empty_like(x),
        weight.new_empty((x.size(0) // rows, 768)),
        weight.new_empty(x.shape) if branch else x.new_empty(0),
    )


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, branch, w, eps, rows, warps):
        z = x if branch is None else x + branch.bfloat16()
        y, inv = torch.ops.aten._fused_rms_norm(z.float(), [768], w, eps)
        ctx.save_for_backward(z, w, inv)
        ctx.plan = (branch is not None, rows, warps)
        return y.bfloat16(), z.view_as(z)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, skip):
        x, w, inv = ctx.saved_tensors
        dx, partial, dbranch = _backward(
            x, w, inv, dy.contiguous(), skip.contiguous(), *ctx.plan
        )
        return dx, dbranch if ctx.plan[0] else None, partial.sum(0), None, None, None


def residual_norm(x, branch, norm, rows=4, warps=4):
    if branch is not None and (
        branch.dtype != torch.float32 or branch.shape != x.shape
    ):
        raise ValueError("Expected FP32 expert output matching the residual")
    return _Norm.apply(x, branch, norm.weight, norm.eps, rows, warps)
