"""Experimental dense SiTU with NVFP4 forward and MS-EDEN NVFP4 adjoints."""

from dataclasses import replace

import torch

from .configs.nvfp4_mlp import NVFP4MLPConfig
from .experimental_ms_eden import _random_gradient
from .fp4_mlp import _key, _mlp_op, _parse, _projection, _validate

DEFAULT = NVFP4MLPConfig(hidden_dtype="bf16")
_WIDE = replace(DEFAULT, down=replace(DEFAULT.down, region_ownership="cta"))


def forward_config(hidden_width, *, four_over_six=False):
    """Matched projection schedules, with optional native 1x16 scale selection."""
    config = DEFAULT if hidden_width <= 2048 else _WIDE
    if not four_over_six:
        return config

    def adaptive(proj):
        return replace(
            proj,
            tensor_scale_mode="exact_four_over_six",
            quant=replace(proj.quant, block_scale_selection="four_over_six"),
        )

    return replace(config, gate_up=adaptive(config.gate_up), down=adaptive(config.down))


@torch.library.custom_op(
    "rtx_experimental::situ_recompute",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor x, Tensor gu, Tensor? dh, str key, bool need_hidden) -> (Tensor?, Tensor?)",
)
def _recompute(
    x: torch.Tensor,
    gu: torch.Tensor,
    dh: torch.Tensor | None,
    key: str,
    need_hidden: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Rerun the fused gate projection once for the requested outputs."""
    c = _parse(key)
    m, k = x.shape
    h = gu.shape[0] // 2
    if (
        c.hidden_dtype != "bf16"
        or gu.shape != (2 * h, k)
        or x.dtype != torch.bfloat16
        or gu.dtype != x.dtype
    ):
        raise ValueError("Expected BF16 SiTU inputs")
    if any(t.device != x.device or not t.is_contiguous() for t in (x, gu)):
        raise ValueError("Expected contiguous inputs on one device")
    if min(m, k, h) <= 0 or any(v % 128 for v in (m, k, h)) or c.rejection(m, k, h, k):
        raise ValueError("Invalid SiTU projection dimensions or configuration")
    if dh is not None and (
        dh.shape != (m, h)
        or dh.device != x.device
        or dh.dtype != x.dtype
        or not dh.is_contiguous()
    ):
        raise ValueError("Invalid hidden adjoint")
    dp, hidden = _buffers(x, gu, dh, key, need_hidden)
    with torch.cuda.device(x.device):
        if dh is None:
            if not need_hidden:
                raise ValueError("Expected at least one recomputed result")
            _projection(x, gu, c)(x, gu, hidden)
        else:
            _projection(x, gu, c, True if need_hidden else "grad_only")(
                x, gu, dp, dh, hidden
            )
    return dp, hidden


@_recompute.register_fake
def _buffers(x, gu, dh, key, need_hidden):
    return (
        None if dh is None else x.new_empty((x.shape[0], gu.shape[0])),
        x.new_empty((x.shape[0], gu.shape[0] // 2)) if need_hidden else None,
    )


class _SiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, key, schedule):
        ctx.key, ctx.schedule = key, schedule
        ctx.save_for_backward(x, gu, down)
        return _mlp_op(x, gu, down, key)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, gu, down = ctx.saved_tensors
        nx, ng, nd = ctx.needs_input_grad[:3]
        flat = x.view(-1, x.shape[-1])
        dy = dy.contiguous().view(-1, down.shape[0])
        # Each contraction gets fresh signs shared by its two operands and
        # independent rounding draws. RNG stays outside opaque kernels.
        dh = _random_gradient(dy, down, "dx", ctx.schedule) if nx or ng else None
        dp, hidden = _recompute(flat, gu, dh, ctx.key, nd)
        dd = _random_gradient(dy, hidden, "dw", ctx.schedule) if nd else None
        dx = _random_gradient(dp, gu, "dx", ctx.schedule).view_as(x) if nx else None
        dg = _random_gradient(dp, flat, "dw", ctx.schedule) if ng else None
        return dx, dg, dd, None, None


def ms_eden_mlp(x, gate_up_weight, down_weight, *, config=None, schedule_json="{}"):
    """Bias-free SiTU, BF16 boundaries and hidden, FP32 accumulators.

    All four gradient contractions use MS-EDEN. M (flattened tokens), K, H
    and O must be multiples of 128. No higher-order gradients or saved product.
    """
    if down_weight.ndim != 2:
        raise ValueError("Expected down weight [O,H]")
    if config is None:
        config = forward_config(down_weight.shape[-1])
    if (
        config.hidden_dtype != "bf16"
        or config.gate_backward is not None
        or config.down_backward is not None
        or config.backward_overlap
    ):
        raise ValueError("Requires BF16 hidden and no MXFP8 backward overrides")
    _validate(x, gate_up_weight, down_weight, config)
    if any(
        v % 128 for v in (x.numel() // x.shape[-1], x.shape[-1], *down_weight.shape)
    ):
        raise ValueError("MS-EDEN requires M, K, H and O divisible by 128")
    return _SiTU.apply(x, gate_up_weight, down_weight, _key(config), schedule_json)
