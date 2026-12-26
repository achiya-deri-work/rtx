"""Keep the skip gradient and the FFN RMSNorm adjoint in one warp-local pass."""

import torch
from torch import Tensor

from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.rms_residual import ResidualGrad


@torch.library.custom_op(
    "rtx_experimental::h128_add_norm_grad", mutates_args=(), device_types="cuda"
)
def backward(
    x: Tensor, g: Tensor, inv: Tensor, dy: Tensor, skip: Tensor, rows: int
) -> tuple[Tensor, Tensor]:
    m, d = x.shape
    if (
        not m
        or d not in (768, 1024)
        or m * d >= 2**31
        or rows not in (4, 8, 16)
        or m % (rows * 4)
        or g.shape != (d,)
        or inv.shape != (m,)
        or any(t.shape != x.shape or t.dtype != torch.bfloat16 for t in (x, dy, skip))
        or g.dtype != torch.float32
        or inv.dtype != torch.float32
        or any(
            t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (x, g, inv, dy, skip)
        )
    ):
        raise ValueError("Expected complete aligned decoder rows and FP32 gains")
    dx, part = fake(x, g, inv, dy, skip, rows)
    launch(
        ResidualGrad(rows, 4, width=d),
        m,
        d,
        x,
        g,
        inv,
        dy,
        skip,
        dx,
        part,
        x.new_empty(0),
    )
    return dx, part


@backward.register_fake
def fake(x, g, inv, dy, skip, rows):
    return torch.empty_like(x), g.new_empty((x.shape[0] // rows, x.shape[1]))


class Residual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, branch, g, rows):
        z = x + branch
        v = z.float()
        inv = torch.rsqrt(v.square().mean(-1) + 1e-6)
        ctx.save_for_backward(z, g, inv)
        ctx.rows = rows
        return z, (v * inv[..., None] * g.float()).bfloat16()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, skip, dy):
        z, g, inv = ctx.saved_tensors
        dx, part = backward(
            z.flatten(0, 1),
            g.float(),
            inv.flatten(),
            dy.contiguous().flatten(0, 1),
            skip.contiguous().flatten(0, 1),
            ctx.rows,
        )
        grad = dx.view_as(z)
        return grad, grad, part.sum(0).to(g.dtype), None
