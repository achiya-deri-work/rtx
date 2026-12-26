"""Dual-format training schedules for full SM120 expert panels."""

import torch

from rtx.fp4 import _outer_tensor_scale
from rtx.runtime import load_kernel_symbol

from . import _nvfp4_moe as nv


def _outputs(x):
    e, c, d = x.shape
    return (
        x.new_empty((e * c, d // 2), dtype=torch.uint8),
        x.new_empty((e * c // 128, d // 128, 1024), dtype=torch.float8_e4m3fn),
        x.new_empty((e * d, c), dtype=torch.float8_e4m3fn),
        x.new_empty((e * d, c // 32), dtype=torch.uint8),
    )


@torch.library.custom_op("rtx::expert_dual_pack", mutates_args=(), device_types="cuda")
def dual_pack(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        x.ndim != 3
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 8
        or x.numel() >= 2**31
        or scale.dtype != torch.float32
        or scale.device != x.device
        or scale.numel() != 1
    ):
        raise ValueError(
            "Expected aligned contiguous BF16 expert weights and one FP32 scale"
        )
    e, c, d = x.shape
    if not (
        0 < e <= 65535
        and c > 0
        and c % 128 == 0
        and d > 0
        and d % 128 == 0
        and c // 64 <= 65535
    ):
        raise ValueError("Expected full expert tensor tiles")
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise ValueError("Expert dual packing requires SM120")
    results = _outputs(x)
    with torch.cuda.device(x.device):
        load_kernel_symbol("nvfp4_expert_dual", "pack")(x, scale, results)
    return results


@dual_pack.register_fake
def _fake(x, scale):
    return _outputs(x)


@torch.library.custom_op(
    "rtx::packed_expert_down", mutates_args=(), device_types="cuda"
)
def packed_down(
    ax: torch.Tensor,
    sx: torch.Tensor,
    aw: torch.Tensor,
    sw: torch.Tensor,
    factors: torch.Tensor,
    e: int,
) -> torch.Tensor:
    from rtx.configs.nvfp4 import NVFP4Problem
    from rtx.configs.pingpong import pingpong_config
    from rtx.fp4 import _packed_fp4_view

    if not 0 < e <= 65535 or ax.ndim != 2 or aw.ndim != 2:
        raise ValueError("Expected expert-major matrices")
    m, n, h = ax.size(0) // e, aw.size(0) // e, ax.size(1) * 2
    if (
        min(m, n) <= 0
        or h not in (128, 256)
        or e * max(m * n, m * h, n * h) >= 2**31
        or ax.dtype != torch.uint8
        or aw.dtype != torch.uint8
        or sx.dtype != torch.float8_e4m3fn
        or sw.dtype != torch.float8_e4m3fn
        or sx.shape != (e * m // 128, h // 128, 1024)
        or sw.shape != (e * n // 128, h // 128, 1024)
        or any(t.data_ptr() % 16 for t in (ax, aw, sx, sw))
        or torch.cuda.get_device_capability(ax.device) != (12, 0)
        or ax.shape != (e * m, h // 2)
        or aw.shape != (e * n, h // 2)
        or m % 128
        or n % 128
        or h % 128
        or factors.shape != (2,)
        or factors.dtype != torch.float32
        or any(
            x.device != ax.device or not x.is_contiguous()
            for x in (ax, sx, aw, sw, factors)
        )
    ):
        raise ValueError("Expected paired full expert operands")
    out = ax.new_empty((e * m, n), dtype=torch.bfloat16)
    with torch.cuda.device(ax.device):
        gemm = load_kernel_symbol("nvfp4_gemm", "compile_nvfp4_grouped_gemm")
        gemm(
            NVFP4Problem(m, n, h),
            pingpong_config(fp4=True, tile_k=h),
            experts=e,
            outer_factor_mode="pair",
        )(_packed_fp4_view(ax), _packed_fp4_view(aw), sx, sw, out, factors)
    return out


@packed_down.register_fake
def _down_fake(ax, sx, aw, sw, factors, e):
    return ax.new_empty((ax.size(0), aw.size(0) // e), dtype=torch.bfloat16)


def scales(a, b):
    return torch.cat(
        (_outer_tensor_scale(a, "power2"), _outer_tensor_scale(b, "power2"))
    )


class DualExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, ids, w, inv, save_product):
        e, c = ids.shape
        n, d = x.shape
        ctx.shape = shape = (n, d, e, c, inv.size(1), down.size(2))
        if nv._panel_schedule(*shape) is None:
            raise ValueError("Unsupported expert panel")
        ctx.cfg = cfg = nv._config(inv.size(1))
        f = scales(x, gu)
        data, blocks, gt, sgt = dual_pack(gu, f[1:])
        pre = nv._gate(x, gu, ids, inv, f, "amax", data, blocks)
        gate, up = pre.float().chunk(2, -1)
        product = (torch.nn.functional.silu(gate) * up).bfloat16()
        f = scales(product, down)
        dw, sw, dt, sdt = dual_pack(down, f[1:])
        if save_product:
            p, s, ht, sht = dual_pack(product, f[:1])
            out = packed_down(p, s, dw, sw, f, e)
            extra = (ht, sht)
        else:
            out = nv._packed_down(product, down, f, dw, sw).flatten(0, 1)
            extra = ()
        (y,) = nv._run(
            shape,
            cfg,
            "nvfp4_combine",
            [x, gu.flatten(0, 1), down.flatten(0, 1), ids, w, inv, out],
        )
        ctx.save_for_backward(x, ids, w, inv, pre, out, dt, sdt, gt, sgt, *extra)
        ctx.gu_shape = gu.shape
        ctx.down_shape = down.shape
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, ids, w, inv, pre, out, dt, sdt, gt, sgt, *extra = ctx.saved_tensors
        pre = pre.flatten(0, 1)
        # Original weights and the dense product are unused in these plans.
        args = [
            x,
            gt,
            dt,
            ids,
            w,
            inv,
            dy.contiguous(),
            pre,
            pre,
            out,
            dt,
            sdt,
            gt,
            sgt,
            *extra,
        ]
        phase = (
            "nvfp4_backward_panels_saved_product"
            if extra
            else "nvfp4_backward_panels_saved_weights"
        )
        dx, dgu, dd, dr = nv._run(ctx.shape, ctx.cfg, phase, args)
        return dx, dgu.view(ctx.gu_shape), dd.view(ctx.down_shape), None, dr, None, None
