"""Project half a native expert weight panel without repacking weights."""

from functools import lru_cache

from cutlass import BFloat16, Float4E2M1FN, Float32, cute

from ..configs.nvfp4 import NVFP4Problem
from ..configs.pingpong import pingpong_config
from .nvfp4_gemm import _fake_nvfp4_scales
from .pingpong import PingPongGemm


@lru_cache(maxsize=64)
def compile_half_panel(e, c, k, half, wide, tile=128, *, combine=None):
    if combine is None:
        combine = k == 128
    if (
        half not in (0, 1)
        or k not in ((128, 256) if combine else (256, 512))
        or e <= 0
        or tile not in (128, 256)
        or k % tile
    ):
        raise ValueError("Expected H128 or H256 down or dX with one native weight panel")
    cfg = pingpong_config(fp4=True, tile_k=tile)
    kernel = PingPongGemm(
        NVFP4Problem(c, 128, k),
        cfg,
        experts=e,
        outer_factor_mode="pair" if combine else "expert_row",
    )
    # B remains [E,128,K], with one scale tile per expert and K128.
    # Both halves use the same tile count and write [E,C,64].
    kernel.tile_shape_mnk = (128, 64, tile)
    kernel.panel_half = half
    kernel.defer_store_tail = True
    kernel.order_depth = 1
    if wide:
        kernel.epi_tile = (64, 64)
        if tile == 256:
            kernel.epi_stage = 2

    def matrix(t, r, n):
        return cute.runtime.make_fake_tensor(t, (r, n), stride=(n, 1), assumed_align=16)

    return cute.compile(
        kernel,
        matrix(Float4E2M1FN, e * c, k),
        matrix(Float4E2M1FN, e * 128, k),
        _fake_nvfp4_scales(e * c, k, cfg),
        _fake_nvfp4_scales(e * 128, k, cfg),
        matrix(BFloat16, e * c, 64),
        cute.runtime.make_fake_tensor(
            Float32, (2 if combine else e * c,), stride=(1,), assumed_align=4
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
