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


def _grad_rows(n):
    # Keep more of the FP32 gain reduction in registers for long sequences.
    return 16 if n in (15360, 30720) else 4


def residual_norm(x, branch, norm, rows=None, warps=4):
    if branch is not None and (
        branch.dtype != torch.float32 or branch.shape != x.shape
    ):
        raise ValueError("Expected FP32 expert output matching the residual")
    if rows is None:
        rows = _grad_rows(x.size(0))
    return _Norm.apply(x, branch, norm.weight, norm.eps, rows, warps)


@torch.library.custom_op("rtx::expert_combine_norm", mutates_args=(), device_types="cuda")
def _combine_norm(
    source: Tensor, inverse: Tensor, weights: Tensor, skip: Tensor, gain: Tensor,
    ordered: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Combine dense physical slots and normalize the rounded D768 residual."""
    from .runtime import load_kernel_symbol

    if skip.ndim != 2:
        raise ValueError("Expected a residual matrix")
    n = skip.size(0)
    if (
        skip.shape != (n, 768)
        or n == 0
        or n % 16
        or skip.dtype != torch.bfloat16
        or source.shape != (weights.numel(), 768)
        or source.dtype != torch.bfloat16
        or not 0 < source.numel() < 2**31
        or skip.numel() >= 2**31
        or weights.ndim != 2
        or weights.dtype != torch.float32
        or inverse.shape != (n, 4)
        or inverse.dtype != torch.int64
        or gain.shape != (768,)
        or gain.dtype != torch.float32
        or any(
            t.device != skip.device or not t.is_contiguous()
            for t in (source, inverse, weights, skip, gain)
        )
    ):
        raise ValueError("Expected D768 BF16 slots, four inverse indices and FP32 weights")
    kernel = load_kernel_symbol("rms_residual", "CombineNorm")
    op = kernel(4, 32, ordered=True) if ordered else kernel(8, 64)
    launch = load_kernel_symbol("mxfp8_saved", "launch")
    outputs = _combine_fake(source, inverse, weights, skip, gain)
    aligned = [
        a if a.data_ptr() % (4 * a.element_size()) == 0 else a.clone()
        for a in (source, skip, gain)
    ]
    launch(op, n, 768, aligned[0], inverse, weights, aligned[1], aligned[2], *outputs)
    return outputs


@_combine_norm.register_fake
def _combine_fake(source, inverse, weights, skip, gain, ordered=False):
    return torch.empty_like(skip), torch.empty_like(skip), gain.new_empty((skip.size(0), 1))
