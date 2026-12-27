"""Fused GLU epilogue on interleaved, optimizer-prepared gate/up rows."""

import torch
from torch import Tensor

from .. import fp8
from ._linear import gradients


@torch.library.custom_op("rtx::optim_glu", mutates_args=(), device_types="cuda")
def gate(
    x: Tensor, q: Tensor, s: Tensor, activation: str, vec: int, dh: Tensor | None
) -> tuple[Tensor, Tensor]:
    from ..configs.glu import MXFP8GLUGemmConfig, MXFP8GLUPrequantConfig
    from ..kernels.mxfp8 import MXFP8Problem
    from ..kernels.mxfp8_glu_prequant import compile_prequant_glu
    from ..kernels.mxfp8_quant import compile_mxfp8_quant

    m, k = x.shape
    n = q.size(0)
    c = MXFP8GLUPrequantConfig(gemm=MXFP8GLUGemmConfig(glu_quant_vec=vec))
    prob = MXFP8Problem(m, n, k)
    reason = c.rejection(prob, "mxfp8")
    if reason:
        raise ValueError(reason)
    if (
        x.dtype != torch.bfloat16
        or q.dtype != torch.float8_e4m3fn
        or s.dtype != torch.float8_e8m0fnu
        or q.shape != (n, k)
        or s.shape != (n, k // 32)
        or k % 128
        or n % 256
        or activation not in ("silu", "gelu", "relu")
        or any(t.device != x.device or not t.is_contiguous() for t in (q, s, x))
    ):
        raise ValueError("Invalid prepared GLU operands")
    with torch.cuda.device(x.device):
        qx = x.new_empty((m, k), dtype=q.dtype)
        sx = x.new_empty((m, k // 32), dtype=s.dtype)
        compile_mxfp8_quant(m, k, c.quant)(x if x.data_ptr() % 16 == 0 else x.clone(), qx, sx)
        h, codes = _fake(x, q, s, activation, vec, dh)
        if dh is None:
            compile_prequant_glu(prob, c.gemm, activation, "mxfp8")(qx, q, sx, s, h, codes)
        else:
            from ..kernels.mxfp8_mlp import compile_prequant_glu_derivative

            if dh.dtype != x.dtype or dh.device != x.device or dh.shape != (m, n // 2):
                raise ValueError("Invalid GLU gradient")
            compile_prequant_glu_derivative(prob, c.gemm, activation)(qx, q, sx, s, h, dh.contiguous())
    return h, codes


@gate.register_fake
def _fake(x, q, s, activation, vec, dh):
    if dh is not None:
        return x.new_empty((x.size(0), q.size(0))), x.new_empty(0, dtype=torch.uint8)
    m, n = x.size(0), q.size(0)
    return (q.new_empty((m, n // 2)), x.new_empty((m, n // 64), dtype=torch.uint8))


class MLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, g, sg, gt, sgt, w, sw, wt, swt, activation, mx, dw, vec):
        h, codes = gate(x, g, sg, activation, vec, None)
        ctx.save_for_backward(x, gu, down, gt, sgt, wt, swt, h, codes, g, sg)
        ctx.opts = activation, mx, dw, vec
        return fp8._mxfp8_linear_prequantized_op(
            h,
            w,
            codes.view(torch.float8_e8m0fnu),
            sw,
            x.size(0),
            w.size(0),
            h.size(1),
            "row_major",
            "row_major",
            mx[0],
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from ..mlp import _dequant_op

        x, gu, down, gt, sgt, wt, swt, h, codes, g, sg = ctx.saved_tensors
        activation, mx, key, vec = ctx.opts
        dy = dy.contiguous()
        dh, dd = gradients(dy, _dequant_op(h, codes, h.size(1)), down, wt, swt, mx, key[1], (True, True))
        dp, _ = gate(x, g, sg, activation, vec, dh)
        dx, dg = gradients(dp, x, gu, gt, sgt, mx, key[0], ctx.needs_input_grad)
        return (dx, dg, dd) + (None,) * 12
