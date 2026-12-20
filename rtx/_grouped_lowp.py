"""Experimental full-tile grouped projections. First-order MXFP8 straight-through backward."""

import torch
import torch.nn.functional as F
from torch import Tensor

from .configs.pingpong import pingpong_config


def _validate(a, b):
    if a.ndim != 3 or b.ndim != 3 or a.shape[::2] != b.shape[::2]:
        raise ValueError("Expected [E,M,K] and [E,N,K]")
    e, m, k = a.shape
    n = b.shape[1]
    if (
        min(e, m, n, k) < 1
        or any(i % 128 for i in (m, n, k))
        or e * max(m * n, m * k, n * k) >= 2**31
    ):
        raise ValueError(
            "Grouped GEMM needs positive complete 128 tiles and int32 offsets"
        )
    if a.device != b.device or any(
        t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (a, b)
    ):
        raise ValueError("Expected contiguous BF16 on the same device")


@torch.library.custom_op("rtx::expert_mm", mutates_args=(), device_types="cuda")
def _expert_mm(a: Tensor, b: Tensor, factors: Tensor | None) -> Tensor:
    from .runtime import validate_runtime_environment

    validate_runtime_environment()
    _validate(a, b)
    e, m, k = a.shape
    n = b.shape[1]
    with torch.cuda.device(a.device):
        if torch.cuda.get_device_capability(a.device) != (12, 0):
            raise ValueError("Grouped ping-pong requires SM120")
        x, w = (
            t.view(-1, k) if t.data_ptr() % 16 == 0 else t.clone().view(-1, k)
            for t in (a, b)
        )
        out = a.new_empty((e * m, n))
        if factors is not None:
            if (
                factors.device != a.device
                or factors.dtype != torch.float32
                or factors.shape != (2,)
                or not factors.is_contiguous()
            ):
                raise ValueError(
                    "Expected a pair of contiguous FP32 outer scales on the operand device"
                )
            from .configs.nvfp4 import NVFP4Problem, NVFP4QuantConfig
            from .fp4 import _empty_nvfp4_scales, _packed_fp4_view
            from .kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm
            from .kernels.nvfp4_quant import compile_nvfp4_dual_quant

            cfg = pingpong_config(fp4=True, tile_k=256 if k % 256 == 0 else 128)
            q = NVFP4QuantConfig(
                scale_layout="mma128",
                values_per_lane=8,
                load_bits=128,
                packed_store_bits=32,
            )
            ax, aw = (
                a.new_empty((r, k // 2), dtype=torch.uint8) for r in (e * m, e * n)
            )
            sx, sw = (_empty_nvfp4_scales(r, k, q, a.device) for r in (e * m, e * n))
            compile_nvfp4_dual_quant(e * m, e * n, k, q)(
                x, w, ax, aw, sx, sw, factors[:1], factors[1:]
            )
            compile_nvfp4_grouped_gemm(
                NVFP4Problem(m, n, k), cfg, experts=e, outer_factor_mode="pair"
            )(_packed_fp4_view(ax), _packed_fp4_view(aw), sx, sw, out, factors)
        else:
            from .configs.mxfp8 import MXFP8Problem, MXFP8QuantConfig
            from .kernels.mxfp8_moe_prepared import compile_expert_packed_gemm
            from .kernels.mxfp8_quant import compile_mxfp8_dual_quant

            q = MXFP8QuantConfig(
                scale_layout="mma128", quant_math="fp32", quant_amax="fp32"
            )
            ax, aw = (
                a.new_empty((r, k), dtype=torch.float8_e4m3fn) for r in (e * m, e * n)
            )
            sx, sw = (
                a.new_empty((r // 128, k // 128, 512), dtype=torch.float8_e8m0fnu)
                for r in (e * m, e * n)
            )
            compile_mxfp8_dual_quant(e * m, e * n, k, q)(x, w, ax, aw, sx, sw)
            compile_expert_packed_gemm(e, MXFP8Problem(m, n, k), pingpong_config())(
                ax, aw, sx.view(e * m, -1), sw.view(e * n, -1), out, out
            )
        return out.view(e, m, n)


@_expert_mm.register_fake
def _fake_mm(a, b, factors):
    _validate(a, b)
    return a.new_empty((a.shape[0], a.shape[1], b.shape[1]))


def _save(ctx, inputs, output):
    a, b, _ = inputs
    ctx.save_for_backward(a, b)


def _backward(ctx, dy):
    a, b = ctx.saved_tensors
    da = (
        _mm(dy.contiguous(), b.mT.contiguous(), False)
        if ctx.needs_input_grad[0]
        else None
    )
    db = (
        _mm(dy.mT.contiguous(), a.mT.contiguous(), False)
        if ctx.needs_input_grad[1]
        else None
    )
    return da, db, None


_expert_mm.register_autograd(_backward, setup_context=_save)


def _mm(a, b, fp4):
    factors = None
    if fp4:
        from .fp4 import _outer_tensor_scale

        # Visible to Inductor. Keep small expert weights above the E4M3
        # scale floor and compensate inside the FP32 GEMM epilogue.
        factors = torch.cat(
            (_outer_tensor_scale(a, "power2"), _outer_tensor_scale(b, "power2"))
        )
    return _expert_mm(a, b, factors)


def routed(x, gu, down, route, backend):
    ids, weights, inverse = route.expert_ids, route.route_weights, route.inverse
    e, c = ids.shape
    gathered = x[ids]
    if len(route) == 3 and inverse.numel() != ids.numel():
        # Balanced pools can include dummy assignments. Never train on those.
        slots = torch.arange(e * c, device=x.device).view(e, c)
        gathered = gathered.masked_fill(
            ~inverse[ids].eq(slots[..., None]).any(-1, keepdim=True), 0
        )

    def project(a, b):
        if backend == "torch":
            return torch.bmm(a, b.mT)
        return _mm(a, b, backend == "nvfp4")

    if backend != "torch" and c % 128:
        gathered = F.pad(gathered, (0, 0, 0, (-c) % 128))
    gate, up = project(gathered, gu).float().chunk(2, -1)
    out = project((F.silu(gate) * up).bfloat16(), down)[:, :c]
    if len(route) == 3:
        return (
            out.flatten(0, 1)[inverse].float() * weights.flatten()[inverse][..., None]
        ).sum(1)
    valid = inverse >= 0
    safe = inverse.clamp_min(0)
    mix = weights.flatten()[safe].masked_fill(~valid, 0.0)
    return (out.flatten(0, 1)[safe].float() * mix[..., None]).sum(1)
