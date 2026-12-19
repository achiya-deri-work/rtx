"""Shared schedule transformations for MXFP8 MLP defaults and tuning."""
from dataclasses import replace
from functools import lru_cache


def _materialized_backward_leg(current, leg, rows):
    """Preserve arithmetic/tiles while coupling compatible scale transport."""
    from math import gcd
    original=getattr(current,leg)
    quant=replace(original.quant_a,scale_layout="row_major",
                  transposed_tile_rows=rows)
    quant_b=(None if original.quant_b is None else
             replace(original.quant_b,scale_layout="row_major",
                     transposed_tile_rows=rows))
    scale_vec=gcd(original.gemm.scale_load_vec,original.gemm.tile_k//32)
    gemm=replace(original.gemm,scale_layout="row_major",
                 scale_role="consumers",scale_load_vec=scale_vec)
    if gemm.tile_m==64 and gemm.stages==1:
        # A native one-stage/TMA schedule cannot switch to the quarantined
        # row-major consumer variant. Preserve its tile/stage count and use
        # the supported producer owner; both owners/stages remain tuneable.
        gemm=replace(gemm,scale_role='producer')
    if leg=="dx":
        # Token rows may not fill an M tile; TMA stores require full tiles.
        gemm=replace(gemm,epilogue="direct",store_vec=1)
    changed=replace(original,backend="decomposed",quant_a=quant,
                    quant_b=quant_b,gemm=gemm)
    return replace(current,quant_schedule="per_matmul",**{leg:changed})


def materialized_dw_config(current, rows=128):
    """Reach dW materialization for 32-aligned ragged reductions.

    A bare backend switch can inherit mma128/TMA scale transport, rejecting
    useful reductions such as M=11296 before they are ever benchmarked.
    """
    return _materialized_backward_leg(current,"dw",rows)


def materialized_dx_config(current, rows=128):
    """Materialize dX operands while retaining the current GEMM tile choice."""
    return _materialized_backward_leg(current,"dx",rows)


def _materialized_pair(current, n, k):
    from math import gcd
    return materialized_dx_config(materialized_dw_config(current, max(32, gcd(128, n, k))),
                                  max(32, gcd(128, k)))


def _prepared_split_base(base, w):
    """Complete preparation and legal transpose tiles for both projections."""
    return replace(base, gate_backend="prequant", down_backend="prequant", recompute_backend="prequant",
        gate_backward=_materialized_pair(base.gate_backward,2*w["h"],w["k"]),
        down_backward=_materialized_pair(base.down_backward,w["o"],w["h"]),
        recompute=replace(base.recompute,gemm=replace(base.recompute.gemm,
            tile_m=128,tile_n=64,atom_layout_m=4,atom_layout_n=2,glu_grad_load="prefetch")))


def split_weight_gradient(current, m, value):
    from ._bwd_search import reduction_chunk
    tile=reduction_chunk(m,value,current.dw.gemm.tile_k if current.dw.backend=='decomposed'
                         else current.dw.fused.bf16_tile_k)
    dw=replace(current.dw,
               reduction="full_fp32" if value==1 else "split_fp32_workspace",
               split_reduction=value,reduction_tile=0 if value==1 or current.dw.split_partition=='balanced' else tile,
               split_partition='uniform' if value==1 else current.dw.split_partition,
               workspace_epilogue="none" if value==1 else "tree",
               gemm=replace(current.dw.gemm,epilogue="direct",store_vec=1,
                            epilogue_stages=1,tiles_per_cta=1,tile_locality="raster"))
    return replace(current, dw=dw)


@lru_cache(maxsize=128)
def training_default_key(m, k, h, o, saved=False):
    from .mlp import _config_key
    return _config_key(training_default(m, k, h, o, saved))


@lru_cache(maxsize=128)
def training_default(m, k, h, o, saved=False):
    """Prepare high-reuse operands once. No device queries, timing or disk I/O."""
    from .mlp import DEFAULT_MLP_CONFIG as base
    from .configs.glu import prequant_recompute_rejection
    from .fp8_bwd import _default_bwd_config
    from .kernels.mxfp8 import MXFP8Problem

    if m < 2048 or min(k, h, o) < 256 or any(d % 128 for d in (m, k, h, o)):
        return base
    gate = MXFP8Problem(m, 2*h, k)
    down = MXFP8Problem(m, o, h)
    c = _prepared_split_base(replace(base, gate_backward=_default_bwd_config(gate),
                                     down_backward=_default_bwd_config(down)), dict(k=k, h=h, o=o))

    def bulk(gemm):
        return replace(gemm, epilogue="tma", store_vec=4)

    def backward(plan, problem):
        dx = replace(plan.dx, gemm=bulk(plan.dx.gemm))
        plan = replace(plan, dx=dx)
        # Aim for a grid of at least 128 CTAs on narrow dW, while
        # bounding partials to 16 MiB per leg and four panels per split.
        g = plan.dw.gemm
        grid = (problem.n // g.tile_m) * (problem.k // g.tile_n)
        parts = 1
        while (parts < 16 and grid * parts < 128 and
               8 * parts * g.tile_k <= m and
               2 * parts * problem.n * problem.k * 4 <= 16 * 1024**2):
            parts *= 2
        if parts > 1:
            plan = split_weight_gradient(plan, m, parts)
        return plan

    c = replace(c, down_gemm=bulk(c.down_gemm),
                gate_backward=backward(c.gate_backward, gate),
                down_backward=backward(c.down_backward, down))
    if (c.gate_prequant.rejection(gate, "mxfp8") or c.down_quant.rejection(o, h)
            or c.down_gemm.rejection(down) or c.recompute.rejection(gate, "mxfp8")
            or prequant_recompute_rejection(c.recompute.gemm)
            or c.gate_backward.implementation_rejection(gate)
            or c.down_backward.implementation_rejection(down)):
        return base
    return replace(c, saved_reblock=True) if saved else c
