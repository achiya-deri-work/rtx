"""Whole-schedule proposals. Keep quantization, partitioning and saved-state policy."""

from dataclasses import replace

from ..configs.pingpong import pingpong_config, pingpong_glu_config


def supported(device):
    return tuple(device.get("capability") or ()) == (12, 0)


def backward(config, *, include_dw=True):
    changes = {}
    for name in ("dx", "dw") if include_dw else ("dx",):
        leg = getattr(config, name)
        if (
            leg.backend == "decomposed"
            and leg.reduction == "full_fp32"
            and leg.gemm.scale_layout in ("row_major", "mma128")
        ):
            changes[name] = replace(
                leg, gemm=pingpong_config(layout=leg.gemm.scale_layout)
            )
    return replace(config, **changes)


def mlp(config, *, training=True, forward=True, gate=False):
    changes = {}
    if (
        gate
        and config.gate_backend == "prequant"
        and config.gate_prequant.gemm.scale_layout in ("row_major", "mma128")
    ):
        gemm = pingpong_glu_config(
            layout=config.gate_prequant.gemm.scale_layout,
            silu_math=config.gate_up.glu_silu_math,
        )
        changes["gate_prequant"] = replace(config.gate_prequant, gemm=gemm)
    if forward and config.down_backend in ("producer_quantized", "prequant"):
        changes["down_gemm"] = pingpong_config(layout="row_major")
    if training:
        for name in ("gate_backward", "down_backward"):
            changes[name] = backward(getattr(config, name))
    return replace(config, **changes)


def narrow_saved_mlp(m, k, h, o):
    """A narrow shared expert has half as many output tiles in down dW."""
    from .._mlp_schedules import split_weight_gradient, training_default
    from ..kernels.mxfp8_bwd import DEFAULT_MXFP8_BWD_CONFIG

    if (
        k != o
        or m < 4096
        or not 256 <= h <= k // 2
        or any(i % 128 for i in (m, k, h))
        or 8 * o * h * 4 > 16 * 1024**2
    ):
        return None
    cfg = training_default(m, k, h, o, True)
    if not cfg.saved_reblock:
        return None
    bwd = replace(DEFAULT_MXFP8_BWD_CONFIG, quant_schedule="vector_quad")
    return replace(
        mlp(cfg, gate=True),
        gate_backward=backward(split_weight_gradient(bwd, m, 4)),
        down_backward=backward(split_weight_gradient(bwd, m, 8)),
    )


def experts(config, *, training=True, stages=None, gate=False):
    from ..configs.moe import STAGES

    p = config.prepared
    if config.family != "grouped_prepared" or p.active_prefix:
        return config
    changes = {}
    if (
        gate
        and not config.gate_up_state
        and p.forward_engine == "packed"
        and p.forward_glu_engine == "legacy"
    ):
        changes["gate_up"] = pingpong_glu_config(
            layout=p.quant.scale_layout, silu_math=p.gate_up.glu_silu_math
        )
    for name in ("down", "down_dx", "gate_dx", "down_dw", "gate_dw"):
        if stages is not None and name not in stages:
            continue
        if name == "down":
            if p.forward_engine != "packed":
                continue
        elif not training:
            continue
        if name.endswith("_dw") and (
            getattr(p, name + "_splits") != 1
            or getattr(p, name + "_engine") != "packed"
        ):
            continue
        if p.transports[STAGES.index(name)] == "tma":
            changes[name] = pingpong_config(layout=p.quant.scale_layout)
    return replace(config, prepared=replace(p, **changes))


def forward_choices(config):
    """Keep the physical scale layout of both operands, including saved buffers."""
    g = config.gemm
    if g.scale_layout not in ("mma128", "row_major"):
        return
    fp4 = g.native_operand_bits == 4
    if fp4 and (g.scale_layout != "mma128" or config.programmatic_dependent_launch):
        return
    for tile in (256, 128) if fp4 else (128,):
        for raster, swizzle in (("n", 1), ("m", 1), ("n", 2)):
            yield replace(
                config,
                gemm=pingpong_config(
                    fp4=fp4,
                    fragment=fp4 and g.regional_scale_epilogue == "fragment_registers",
                    tile_k=tile,
                    raster=raster,
                    swizzle=swizzle,
                    layout=g.scale_layout,
                ),
            )


def linear_opening(adapter, backward_seeds):
    """Offer a matched candidate without perturbing tiny or custom searches."""
    if not supported(adapter.context.device):
        return
    family = adapter.context.family
    w = adapter.context.workload
    if family == "mxfp8_bwd" and backward_seeds:
        from .._bwd_search import native_decomposed_leg
        from ..kernels.mxfp8 import MXFP8Problem

        p = MXFP8Problem(w["m"], w["k"], w["n"])
        if p.m * p.n < 128 * 128 * 64:
            return
        # Reuse dY without sharing the scale between its two orientations.
        from ..kernels.mxfp8_bwd import DEFAULT_MXFP8_BWD_CONFIG

        if adapter.initial_config == DEFAULT_MXFP8_BWD_CONFIG:
            vector = replace(adapter.initial_config, quant_schedule="vector_quad")
            if vector.implementation_rejection(MXFP8Problem(p.m, p.k, p.n)) is None:
                yield backward(vector)
        # Keep a real split dW control for long token reductions.
        for c in backward_seeds[:3]:
            if c.dx.backend == "decomposed" and c.dx.gemm.scale_layout == "mma128":
                yield backward(c, include_dw=False)
                break
        initial = adapter.initial_config
        dx = native_decomposed_leg(initial.dx, p)
        dw = native_decomposed_leg(initial.dw, MXFP8Problem(p.k, p.n, p.m))
        if dx and dw:
            yield backward(replace(initial, dx=dx, dw=dw))
    if w.get("m", 0) * w.get("n", 0) < 128 * 128 * 64:
        return
    if (family == "mxfp8_prequant_fwd" and "layout_transport" in adapter.axes) or (
        family in ("nvfp4_dynamic_fwd", "nvfp4_jit_row_region_fwd", "nvfp4_delayed_fwd")
        and "implementation_anchor" in adapter.axes
    ):
        yield from forward_choices(adapter.initial_config)


def saved_vector_pack(config, mode):
    """Keep the dW partitions and arithmetic, changing only operand preparation."""
    if mode != "both":
        return replace(config, saved_vector_pack=mode)
    down = config.down_backward
    dx = down.dx
    if dx.gemm.mma_schedule != "pingpong":
        return replace(config, saved_vector_pack=mode)
    dx = replace(
        dx,
        gemm=pingpong_config(),
        quant_a=replace(dx.quant_a, scale_layout="mma128"),
        quant_b=replace(dx.resolved_quant_b(), scale_layout="mma128"),
    ).normalized()
    return replace(config, saved_vector_pack=mode, down_backward=replace(down, dx=dx))
