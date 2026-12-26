"""Compile independent pack and GEMM specializations for fixed K512 projections."""

from dataclasses import dataclass
from functools import lru_cache

from cutlass import BFloat16, Float4E2M1FN, Float32, cute

from ..configs.pingpong import pingpong_config
from .eden_projection import HandoffPack
from .mxfp8_saved import launch
from .nvfp4_gemm import _fake_nvfp4_scales
from .pingpong import PingPongGemm
from .projection_resident import ResidentStages
from .projection_vector import Packed, VectorStore, set_vector
from .projection_warp import FrontPack, NativePack, WarpStore


@dataclass(frozen=True)
class Pack(HandoffPack):
    pack_warps: int
    trigger: bool


class Cooperative(PingPongGemm):
    num_warp_groups = 1
    num_threads_per_wg = 256
    mma_warp_shape = (4, 2, 1)
    order_depth = 1
    single_turn = True
    defer_store_tail = True


class Direct(VectorStore, Cooperative):
    pass


class WarpProjection(WarpStore, Cooperative):
    pass


class Resident(ResidentStages, Cooperative):
    fixed_output = True


@lru_cache(maxsize=128)
def compile_product(p, plan, device):
    cfg = pingpong_config(fp4=True, tile_k=plan.k, swizzle=plan.stripe)
    cls = (
        Resident
        if plan.resident
        else (Cooperative if plan.engine == "coop" else PingPongGemm)
    )
    if plan.engine == "vector":
        cls = Direct
    if plan.engine == "warp":
        cls = WarpProjection
    op = cls(p, cfg, outer_factor_mode="pair", dw_tile=(plan.m, plan.n))
    if plan.engine != "ping" and op.count != op.blocks:
        raise ValueError("Cooperative projection requires a single wave")
    op.wait_for_pack = bool(plan.pdl)
    op.ab_stage = plan.stages
    if plan.engine == "warp":
        # The private exchange uses glu_scratch_elems, not a TMA ring.
        op.epi_tile = (64, 64)
        op.epi_stage = 2
    elif plan.engine == "vector":
        set_vector(op, plan.store_n)
    else:
        op.epi_tile = (plan.store_m, plan.store_n)
        op.epi_stage = plan.slots
    op.fixed_projection_scale = True
    op.prefetch_stage = bool(plan.prefetch)
    op.launch_unroll = 512 // plan.k if plan.unroll & 1 else 1
    op.math_unroll = 512 // plan.k - 1 if plan.unroll & 2 else 1
    if plan.resident:
        op.load = plan.engine
        op.reuse_a = plan.overlay
        op.inline_x = plan.pack in ("x", "both")
        op.inline_w = plan.pack in ("w", "both")

    def mat(dtype, rows, cols):
        return cute.runtime.make_fake_tensor(
            dtype, (rows, cols), stride=(cols, 1), assumed_align=16
        )

    factors = cute.runtime.make_fake_tensor(Float32, (2,), stride=(1,), assumed_align=4)
    if plan.pack in ("x", "w", "both"):
        factors = (mat(BFloat16, p.m, p.k), mat(BFloat16, p.n, p.k))
    from ._expert_cache import compile_static

    return compile_static(
        ("projection_product", p, plan),
        op,
        mat(Float4E2M1FN, p.m, p.k),
        mat(Float4E2M1FN, p.n, p.k),
        _fake_nvfp4_scales(p.m, p.k, cfg),
        _fake_nvfp4_scales(p.n, p.k, cfg),
        mat(BFloat16, p.m, p.n),
        factors,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3 --ptxas-options '-O3 -v --maxrregcount=255'",
    )


def run(p, plan, x, w, qx, sx, qw, sw, f):
    from ..fp4 import _packed_fp4_view

    fn = compile_product(p, plan.gemm(), x.device.index)
    y = x.new_empty(p.m, p.n)
    operands = (
        _packed_fp4_view(qx),
        _packed_fp4_view(qw),
        sx.view(-1, 4, 1024),
        sw.view(-1, 4, 1024),
        y,
        (x, w) if plan.pack in ("x", "w", "both") else f,
    )
    args = x, w, f, qx, sx, qw, sw

    def pack(trigger):
        if plan.engine == "warp":
            if plan.pack == "front":
                return FrontPack(p.k, True)
            return NativePack(p.k, True)
        if plan.engine == "vector":
            return Packed(p.k, True, plan.store_n, plan.warps, trigger)
        return Pack(p.k, True, plan.warps, trigger)

    # Only the immediate predecessor may signal the dependent GEMM.
    if plan.pack == "split":
        launch(pack(False), 0, p.n, *args)
    if plan.pack != "both":
        rows = 0 if plan.pack == "x" else p.m
        cols = 0 if plan.pack in ("w", "split") else p.n
        launch(pack(bool(plan.pdl)), rows, cols, *args)
    fn(*operands)
    return y
