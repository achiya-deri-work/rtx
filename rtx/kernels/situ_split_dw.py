"""SM120 split-K dW. Direct FP32 stores, one deterministic reduction to BF16."""

from dataclasses import dataclass
from functools import lru_cache

import cutlass
from cutlass import Float4E2M1FN, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4Problem
from ..configs.pingpong import pingpong_config
from .mxfp8_saved import store_bf4
from .nvfp4_gemm import _fake_nvfp4_scales
from .pingpong import PingPongGemm


class SplitDW(PingPongGemm):
    # Select the direct epilogue hook. No shared C or extra CTA rendezvous.
    glu = True
    order_depth = 1
    glu_scratch_elems = 4

    def __init__(self, problem, cfg, tile, splits):
        if splits not in (2, 4, 8, 16) or problem.k % (cfg.tile_k * splits):
            raise ValueError("Expected complete split-K tiles")
        self.split_k = splits
        super().__init__(problem, cfg, outer_factor_mode="pair", dw_tile=tile)

    def _setup_groups(self):
        pass

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        # Partition_C places adjacent column pairs in adjacent registers.
        for j in cutlass.range_constexpr(cute.size(acc) // 2):
            row = tile[2] * self.m + tile[0] * self.tile_shape_mnk[0] + coords[2 * j][0]
            col = tile[1] * self.tile_shape_mnk[1] + coords[2 * j][1]
            nvvm.inline_ptx_hl(
                "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[
                    out.iterator + row * self.n + col,
                    acc[2 * j],
                    acc[2 * j + 1],
                ],
            )


@dataclass(frozen=True)
class FinishDW:
    splits: int

    @cute.jit
    def __call__(self, src, args, rows: Int32, width: Int32, stream):
        self.kernel(src, args[0], args[1], rows * width).launch(
            grid=(rows * width // 512, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, src, factors, dst, size: Int32):
        t = (cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]) * 4
        total = cute.make_rmem_tensor(4, Float32)
        total.fill(0.0)
        for i in cutlass.range_constexpr(self.splits):
            v = nvvm.inline_ptx_hl(
                "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Float32] * 4,
                read_only_args=[src.iterator + t + i * size],
            )
            for j in cutlass.range_constexpr(4):
                total[j] += v[j]
        factor = factors[0] * factors[1]
        for j in cutlass.range_constexpr(4):
            total[j] *= factor
        store_bf4(dst, t, total)


@lru_cache(maxsize=64)
def compile_dw(m, n, k, tile, splits):
    cfg = pingpong_config(fp4=True, tile_k=128)
    op = SplitDW(NVFP4Problem(m, n, k), cfg, tile, splits)

    def matrix(dtype, r, c):
        return cute.runtime.make_fake_tensor(
            dtype, (r, c), stride=(c, 1), assumed_align=16
        )

    return cute.compile(
        op,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, n, k),
        _fake_nvfp4_scales(m, k, cfg),
        _fake_nvfp4_scales(n, k, cfg),
        matrix(Float32, splits * m, n),
        cute.runtime.make_fake_tensor(Float32, (2,), stride=(1,), assumed_align=4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
