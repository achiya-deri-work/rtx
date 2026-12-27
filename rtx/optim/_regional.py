"""One-sided regional NVFP4 packing with the layer's original epilogue."""

import torch

from .. import fp4


def pack(x, c, weight, out=None):
    m, k = x.shape
    rows = c.weight_scale_region_rows if weight else c.x_scale_region_rows
    if k % 128 or m <= 0 or rows < 1 or (m % 128 and c.quant.scale_layout != "row_major"):
        raise ValueError("Invalid regional operand geometry")
    if x.data_ptr() % 16:
        x = x.clone()
    if out is None:
        q = x.new_empty((m, k // 2), dtype=torch.uint8)
        s = fp4._empty_nvfp4_scales(m, k, c.quant, x.device)
        f = x.new_empty((m + rows - 1) // rows, dtype=torch.float32)
    else:
        q, s, f = out
    fn = fp4.compile_nvfp4_jit_region_dual_quant(
        m,
        0,
        k,
        c.quant,
        rows,
        rows,
        c.tensor_scale_mode,
        c.region_amax_load_bits,
        c.region_amax_unroll,
        c.region_waves,
        "x_first",
        c.region_ownership,
        False,
    )
    fn(x, x, q, q, s, s, f)
    return q, s, f


@torch.library.custom_op("rtx::optim_region", mutates_args=(), device_types="cuda")
def product(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    f: torch.Tensor,
    key: str,
    gate: str,
    dh: torch.Tensor | None,
) -> torch.Tensor:
    from .. import fp4_mlp
    from ..configs.nvfp4 import NVFP4Problem
    from ..kernels.mxfp8_mlp import compile_dequant_hidden
    from ..kernels.nvfp4_mlp import compile_nvfp4_situ

    c = fp4._resolve_forward_config(key)
    m, k = x.shape
    n = q.size(0)
    problem = NVFP4Problem(m, n, k)
    with torch.cuda.device(x.device):
        if (
            x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or q.shape != (n, k // 2)
            or q.dtype != torch.uint8
            or s.dtype != torch.float8_e4m3fn
            or f.dtype != torch.float32
            or f.numel() != (n + c.weight_scale_region_rows - 1) // c.weight_scale_region_rows
            or any(t.device != x.device or not t.is_contiguous() for t in (q, s, f))
        ):
            raise ValueError("Invalid packed regional operands")
        qx, sx, fx = pack(x, c, False)
        args = (fp4._packed_fp4_view(qx), fp4._packed_fp4_view(q), sx, s)
        outer = torch.cat((fx, f))
        y = _fake(x, q, s, f, key, gate, dh)
        if not gate:
            fn = fp4.compile_nvfp4_jit_region_gemm(
                problem, c.gemm, c.x_scale_region_rows, c.weight_scale_region_rows, False
            )
            fn(*args, y, outer)
        else:
            a = fp4_mlp._parse(gate)
            fn = compile_nvfp4_situ(
                problem,
                c.gemm,
                c.x_scale_region_rows,
                c.weight_scale_region_rows,
                a.beta,
                a.linear_beta,
                False if dh is None else "grad_only",
                a.glu_epilogue,
                a.glu_store_vec,
                a.glu_scratch_swizzle,
                a.hidden_dtype,
                a.hidden_quant_vec,
            )
            if dh is not None:
                if dh.shape != (m, n // 2) or dh.device != x.device or dh.dtype != x.dtype:
                    raise ValueError("Invalid SiTU gradient")
                fn(*args, y, (outer, dh.contiguous()))
            elif a.hidden_dtype == "mxfp8":
                z = x.new_empty((m, n // 2), dtype=torch.float8_e4m3fn)
                codes = x.new_empty((m, n // 64), dtype=torch.uint8)
                fn(*args, z, (outer, codes))
                compile_dequant_hidden(m, n // 2)(z, codes.view(torch.float8_e8m0fnu), y)
            else:
                fn(*args, y, outer)
        return y


@product.register_fake
def _fake(x, q, s, f, key, gate, dh):
    return x.new_empty((x.size(0), q.size(0) // (2 if gate and dh is None else 1)))


class Regional(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, edge, q, s, tq, ts, f, key, gate, mx, dw):
        ctx.save_for_backward(x, edge, q, s, tq, ts, f)
        ctx.opts = key, gate, mx, dw
        return product(x, q, s, f, key, gate, None)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from ._linear import gradients

        x, edge, q, s, tq, ts, f = ctx.saved_tensors
        key, gate, mx, dw = ctx.opts
        dy = product(x, q, s, f, key, gate, dy) if gate else dy.contiguous()
        dx, grad = gradients(dy, x, edge, tq, ts, mx, dw, ctx.needs_input_grad)
        return (dx, grad) + (None,) * 9
