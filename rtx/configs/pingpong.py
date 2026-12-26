"""Canonical SM120 warp-group schedules, shared by the runtime and search."""


def pingpong_config(
    *, fp4=False, tile_k=128, raster="n", swizzle=1, layout="mma128", fragment=False
):
    """Build the paired 128×128 CTA. Each group uses a 2×2 warp layout."""
    if fp4:
        from .nvfp4 import NVFP4GemmConfig as Config
    else:
        from .mxfp8 import MXFP8GemmConfig as Config
    width = "64b" if fp4 and tile_k == 128 else "128b"
    kwargs = {}
    if fragment:
        if not fp4:
            raise ValueError("regional factors require NVFP4")
        kwargs.update(
            regional_scale_epilogue="fragment_registers", regional_epilogue_values=2
        )
    return Config(
        **kwargs,
        mma_schedule="pingpong",
        tile_k=tile_k,
        atom_layout_m=4,
        a_swizzle=width,
        b_swizzle=width,
        stages=4 if fp4 and tile_k == 128 else 2,
        epilogue_stages=4,
        scale_layout=layout,
        scale_role="tma" if layout == "mma128" else "producer",
        producer_registers=40,
        consumer_registers=232,
        grid_swizzle=swizzle,
        raster=raster,
        persistent_waves=1,
    )


def pingpong_glu_config(*, layout="row_major", silu_math="division"):
    from dataclasses import asdict

    from .glu import MXFP8GLUGemmConfig

    values = asdict(pingpong_config(layout=layout))
    values.update(
        epilogue="direct", epilogue_stages=1, store_vec=1, glu_silu_math=silu_math
    )
    return MXFP8GLUGemmConfig(**values)


def pingpong_rejection(config, problem):
    try:
        problem.validate()
    except ValueError as exc:
        return str(exc)
    fp4 = config.native_operand_bits == 4
    if type(config.tile_k) is not int or type(config.grid_swizzle) is not int:
        return "ping-pong needs integer tile and swizzle sizes"
    if config.scale_layout != "mma128" and (fp4 or config.scale_layout != "row_major"):
        return "ping-pong needs native scales or row-major MXFP8"
    if config.tile_k not in ((128, 256) if fp4 else (128,)):
        return "ping-pong requires K128 or NVFP4 K256"
    if problem.m % 128 or problem.n % 128 or problem.k % config.tile_k:
        return "ping-pong needs full 128×128 output tiles and complete K tiles"
    # Consecutive blocks can also cover one complete NVFP4 output row
    # of tiles. This reuses the same A tile across all output channels.
    full_n = (
        fp4
        and config.tile_k == 256
        and config.raster == "n"
        and config.grid_swizzle == problem.n // 128
    )
    if not full_n and (config.raster, config.grid_swizzle) not in (
        ("m", 1),
        ("n", 1),
        ("n", 2),
    ):
        return "unsupported ping-pong raster or swizzle"
    if problem.n % (128 * config.grid_swizzle):
        return "ping-pong needs complete N stripes"
    expected = pingpong_config(
        fp4=fp4,
        fragment=fp4 and config.regional_scale_epilogue == "fragment_registers",
        tile_k=config.tile_k,
        raster=config.raster,
        swizzle=config.grid_swizzle,
        layout=config.scale_layout,
    )
    if hasattr(config, "glu_epilogue"):
        if config.glu_silu_math not in (
            "division",
            "shared_reciprocal",
            "approx_reciprocal",
        ):
            return "invalid ping-pong activation math"
        expected = pingpong_glu_config(
            layout=config.scale_layout, silu_math=config.glu_silu_math
        )
    if config != expected:
        return "ping-pong requires the canonical two-group TMA schedule"
    return None
