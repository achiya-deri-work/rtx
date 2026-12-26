"""Dense MXFP8 SwiGLU with explicit preactivation retention on SM120."""

from dataclasses import dataclass, replace
from functools import lru_cache

import torch
from torch import Tensor

from . import _mlp_forward
from .mlp import _backward_keys, _config_key, _parse, _validate

GATE_TILES = ("128x64", "64x64", "128x128", "base")
ADJOINT_TILES = ("separate", "128x128")


@dataclass(frozen=True)
class SavedSwiGLUSchedule:
    """The forward tile and the down-input gradient epilogue can vary independently."""

    gate_tile: str = "128x64"
    tile: str = "separate"

    def __post_init__(self):
        if self.gate_tile not in GATE_TILES or self.tile not in ADJOINT_TILES:
            raise ValueError("Invalid saved SwiGLU schedule")


@lru_cache(maxsize=128)
def _policy(m, k, h, o, gate_tile="base"):
    from ._mlp_schedules import training_default

    cfg = training_default(m, k, h, o, True)
    if not cfg.saved_reblock:
        raise ValueError("Expected M >= 2048, widths >= 256 and full 128-wide tiles")
    if gate_tile != "base":
        if gate_tile not in GATE_TILES:
            raise ValueError("Invalid gate tile")
        from .kernels.mxfp8 import MXFP8Problem

        tm, tn = map(int, gate_tile.split("x"))
        g = replace(
            cfg.gate_prequant.gemm,
            tile_m=tm,
            tile_n=tn,
            atom_layout_m=tm // 32,
            atom_layout_n=2,
            stages=1 if tm == tn == 128 else 2,
            glu_scratch_swizzle="xor_16b",
            glu_quant_vec=4,
        )
        conf = replace(cfg.gate_prequant, gemm=g)
        reason = conf.rejection(MXFP8Problem(m, 2 * h, k), "mxfp8")
        if reason:
            raise ValueError(reason)
        cfg = replace(cfg, gate_prequant=conf)
    gate = cfg.gate_backward
    gate = replace(
        gate,
        dx=replace(gate.dx, quant_launches="separate"),
        dw=replace(gate.dw, quant_launches="separate"),
    )
    # Both consumers receive independently quantized row-major operands.
    for bwd in (gate, cfg.down_backward):
        if bwd.operand_storage != "separate" or bwd.quant_schedule != "per_matmul":
            raise ValueError("Expected independent MXFP8 gradient operands")
        for leg in (bwd.dx, bwd.dw):
            for q in (leg.quant_a, leg.resolved_quant_b()):
                if (q.scale_layout, q.scale_rounding, q.quant_math, q.quant_amax) != (
                    "row_major",
                    "infinity",
                    "fp32",
                    "fp32",
                ):
                    raise ValueError("Expected row-major FP32 quantization")
    return replace(cfg, gate_backward=gate)


@torch.compiler.assume_constant_result
def _key(m, k, h, o, gate_tile="base"):
    return _config_key(_policy(m, k, h, o, gate_tile))


def _check(x, gu, down):
    _validate(x, gu, down, "silu")
    m, k = x.shape
    o, h = down.shape
    if (
        m < 2048
        or min(k, h, o) < 256
        or any(t % 128 for t in (m, k, h, o))
        or max(m * k, m * 2 * h, 2 * h * k, o * h, m * o) >= 2**31
    ):
        raise ValueError(
            "Expected M >= 2048, widths >= 256, 128-wide tiles and 32-bit indexing"
        )
    return m, k, h, o


def _state_specs(m, h, packed):
    if packed:
        return (((2 * m, h), torch.float8_e4m3fn), ((2 * m, h // 32), torch.uint8))
    return (((m, 2 * h), torch.bfloat16), ((0,), torch.uint8))


def _validate_buffers(x, tensors, specs):
    if len(tensors) != len(specs):
        raise ValueError("Wrong number of saved SwiGLU buffers")
    for t, (shape, dtype) in zip(tensors, specs, strict=True):
        if (
            t.device != x.device
            or t.shape != shape
            or t.dtype != dtype
            or not t.is_contiguous()
            or t.data_ptr() % 16
        ):
            raise ValueError(
                f"Expected 16-byte aligned contiguous {shape} {dtype} buffer on {x.device}"
            )


def _states(x, h, packed):
    return tuple(
        x.new_empty(shape, dtype=dtype)
        for shape, dtype in _state_specs(x.size(0), h, packed)
    )


def _check_launch(x, gu, down):
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise RuntimeError("Saved SwiGLU requires SM120")
    if any(t.data_ptr() % 16 for t in (x, gu, down)):
        raise ValueError("Expected 16-byte aligned inputs and weights")
    return _check(x, gu, down)


@torch.library.custom_op(
    "rtx_experimental::mx_glu_save", mutates_args=("buffers",), device_types="cuda"
)
def _save(
    x: Tensor,
    gu: Tensor,
    down: Tensor,
    buffers: list[Tensor],
    packed: bool,
    gate_tile: str,
    situ: bool = False,
) -> None:
    m, k, h, o = _check_launch(x, gu, down)
    key = _key(m, k, h, o, gate_tile)
    fp, byte = torch.float8_e4m3fn, torch.uint8
    _validate_buffers(
        x,
        buffers,
        [
            ((m, o), x.dtype),
            ((m, h), fp),
            ((m, h // 32), byte),
            ((m, k), fp),
            ((2 * h, k), fp),
            ((m, k // 32), byte),
            ((2 * h, k // 32), byte),
            ((o, h), fp),
            ((o, h // 32), byte),
            *_state_specs(m, h, packed),
        ],
    )
    pre, codes = buffers[-2:]
    _mlp_forward._launch(
        x,
        gu,
        down,
        buffers[:-2],
        "situ" if situ else "silu",
        key,
        preactivation=(pre, codes) if packed else pre,
    )


@_save.register_fake
def _save_fake(x, gu, down, buffers, packed, gate_tile, situ=False):
    pass


def _forward(x, gu, down, packed, gate_tile="base", situ=False):
    from .mlp import _resolved_policy

    m, k, h, o = _check(x, gu, down)
    cfg = _resolved_policy(_key(m, k, h, o, gate_tile))
    z, s, a, b = _mlp_forward._allocate(x, gu, down, cfg)
    pre, codes = _states(x, h, packed)
    out = x.new_empty((m, o))
    _save(x, gu, down, [out, z, s, *a, *b, pre, codes], packed, gate_tile, situ)
    return out, z, s, pre, codes


def _operands(gate):
    return [
        t.view(torch.uint8).view(-1)
        for r in (gate.dx, gate.dw)
        for t in (r.quantized_a, r.scales_a)
    ]


@torch.library.custom_op(
    "rtx_experimental::mx_glu_adjoint", mutates_args=(), device_types="cuda"
)
def _adjoint(
    x: Tensor,
    gu: Tensor,
    down: Tensor,
    dy: Tensor,
    z: Tensor,
    s: Tensor,
    pre: Tensor,
    codes: Tensor,
    tile: str,
    situ: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    from ._saved_mlp import _consume_gate
    from .fp8_bwd import _bwd_runner_for_shape
    from .kernels.mxfp8 import MXFP8Problem
    from .kernels.mxfp8_moe_saved import compile_derivative
    from .kernels.mxfp8_saved_dw import reblock

    m, k, h, o = _check_launch(x, gu, down)
    if tile not in ADJOINT_TILES or (situ and tile != "separate"):
        raise ValueError("Invalid SwiGLU adjoint tile")
    packed = bool(codes.numel())
    _validate_buffers(
        x,
        [z, s, pre, codes],
        [
            ((m, h), torch.float8_e4m3fn),
            ((m, h // 32), torch.uint8),
            *_state_specs(m, h, packed),
        ],
    )
    if (
        dy.shape != (m, o)
        or dy.device != x.device
        or dy.dtype != x.dtype
        or not dy.is_contiguous()
    ):
        raise ValueError("Expected contiguous BF16 upstream gradient")
    if dy.data_ptr() % 16:
        dy = dy.clone()
    key = _key(m, k, h, o)
    cfg = _parse(key)
    _, gk, dk = _backward_keys(key, m, k, h, o)
    with torch.cuda.device(x.device):
        d = _bwd_runner_for_shape(MXFP8Problem(m, o, h), dk, x.device)
        g = _bwd_runner_for_shape(MXFP8Problem(m, 2 * h, k), gk, x.device)
        dd = torch.empty_like(down)
        d.dx.quantize(dy, down)
        reblock(dy, z.view(torch.uint8), s, d.dw)
        d.dw.matmul(dd)
        args = _operands(g)
        saved = pre.view(torch.uint8) if packed else pre
        if tile == "separate":
            dh = x.new_empty((m, h))
            d.dx.matmul(dh)
            # A single dense group uses the same dual pack as the grouped
            # derivative. prepared_product leaves the dDown buffers alone.
            compile_derivative(1, m, h, packed, situ=situ, prepared_product=True)(
                dh,
                saved,
                codes,
                z.view(torch.uint8),
                s,
                *args,
                d.dw.quantized_b.view(torch.uint8),
                d.dw.scales_b.view(torch.uint8),
            )
        else:
            from .kernels.mxfp8_glu_adjoint import compile_adjoint

            dx = d.dx
            compile_adjoint(m, h, o, packed, tile)(
                dx.quantized_a,
                dx.quantized_b,
                dx.scales_a,
                dx.scales_b,
                args[0],
                (saved.view(-1), (codes if packed else s).view(-1), *args[1:]),
            )
        dx, dg = _consume_gate(g, x, gu, cfg)
        return dx, dg, dd


@_adjoint.register_fake
def _adjoint_fake(x, gu, down, dy, z, s, pre, codes, tile, situ=False):
    return torch.empty_like(x), torch.empty_like(gu), torch.empty_like(down)


class _Saved(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, packed, tile, gate_tile, situ):
        y, z, s, pre, codes = _forward(x, gu, down, packed, gate_tile, situ)
        ctx.situ = situ
        ctx.tile = tile
        ctx.save_for_backward(x, gu, down, z, s, pre, codes)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, gu, down, z, s, pre, codes = ctx.saved_tensors
        return (
            *_adjoint(
                x, gu, down, dy.contiguous(), z, s, pre, codes, ctx.tile, ctx.situ
            ),
            None,
            None,
            None,
            None,
        )


def saved_swiglu(
    x, gate_up_weight, down_weight, *, state="bf16", schedule=SavedSwiGLUSchedule()
):
    """Experimental SM120 MXFP8 SwiGLU with saved BF16 or MXFP8 gate and up.

    The down gradient always uses the exact packed product. BF16 retention
    rounds both preactivations once, before optional independent compression.
    Inputs and gradients are contiguous BF16 with M >= 2048 and widths >= 256.
    All four matrix dimensions must be multiples of 128.
    """
    if state not in ("bf16", "mxfp8") or not isinstance(schedule, SavedSwiGLUSchedule):
        raise ValueError(
            "Expected bf16 or mxfp8 preactivations and a SavedSwiGLUSchedule"
        )
    _validate(x, gate_up_weight, down_weight, "silu")
    y = _Saved.apply(
        x.view(-1, x.shape[-1]),
        gate_up_weight,
        down_weight,
        state == "mxfp8",
        schedule.tile,
        schedule.gate_tile,
        False,
    )
    return y.view(*x.shape[:-1], down_weight.shape[0])


def saved_situ(x, gate_up_weight, down_weight, *, gate_tile="128x64"):
    """MXFP8 SiTU control with BF16 preactivations and a packed gated product."""
    return _Saved.apply(
        x, gate_up_weight, down_weight, False, "separate", gate_tile, True
    )


def saved_situ_experts(x, gate_up_weight, down_weight, route, *, config):
    """Static packed MXFP8 SiTU experts with saved preactivations."""
    from ._moe_saved import SavedExperts
    from .moe import _config_key
    from .moe import _validate as validate_experts

    validate_experts(x, gate_up_weight, down_weight, *route)
    if not config.gate_up_state:
        raise ValueError("SiTU requires saved gate and up")
    return SavedExperts.apply(
        x, gate_up_weight, down_weight, *route, _config_key(config), False, True
    )
