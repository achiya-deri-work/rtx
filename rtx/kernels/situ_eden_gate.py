"""Native-scale dense SiTU gate with independent warp-group epilogues."""

from functools import lru_cache

import cutlass
from cutlass import BFloat16, Float4E2M1FN, Float32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4Problem
from ..configs.pingpong import pingpong_config
from .nvfp4_gemm import _fake_nvfp4_scales
from .nvfp4_mlp import NVFP4SiTUKernel
from .pingpong import PingPongGemm
from .situ_eden import Codec, Fused
from .situ_eden_adjoint import offset


class Gate(PingPongGemm, Codec):
    glu = True
    # Only the MMA turns alternate. Each 128-thread group owns 16 KiB of
    # scratch and can finish its previous epilogue while the other is busy.
    order_depth = 1
    glu_scratch_elems = 2 * 128 * 32
    stripe = True
    beta = 4.0
    linear_beta = 25.0
    _values = NVFP4SiTUKernel._values
    _tanh = NVFP4SiTUKernel._tanh
    gate_column = Fused.gate_column
    _gate_group = Fused._gate_group

    def _setup_groups(self):
        pass

    @cute.jit
    def store_glu(self, acc, coords, out, aux, tile, wg, partials):
        factors, r, q, s = aux
        factor = factors[0] * factors[1]
        h = self.n // 2
        width = 32
        scratch = cute.make_tensor(
            partials.iterator + wg * 128 * width,
            cute.make_layout((128, width), stride=(width, 1)),
        )
        # A 2x2 warp layout gives each lane 64 gate/up pairs. Consecutive
        # halves cover the low and high 32 hidden columns respectively.
        for p in cutlass.range_constexpr(2):
            for j in cutlass.range_constexpr(32):
                i = p * 32 + j
                lr, lc = coords[2 * i][0], coords[2 * i][1] // 2
                row, col = tile[2] * self.m + tile[0] * 128 + lr, tile[1] * 64 + lc
                scale = factor * r[row]
                gate, up = acc[2 * i] * scale, acc[2 * i + 1] * scale
                if cutlass.const_expr(self.save_pre):
                    word = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[gate, up],
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[out.iterator + offset(row, col, h) * 2, word],
                    )
                z, _, _ = self._values(gate, up)
                scratch[lr, self.gate_column(lr, lc % width)] = z
            cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)
            tid = cute.arch.thread_idx()[0] % 128
            for i in cutlass.range(0, 2, unroll=1):
                lr, lc = (i * 128 + tid) // (width // 16), tid % (width // 16) * 16
                at = (
                    (tile[2] * self.m + tile[0] * 128 + lr) * h
                    + tile[1] * 64
                    + p * width
                    + lc
                )
                self._gate_group(scratch, lr, lc, q, s, at, h)
            cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)


@lru_cache(maxsize=32)
def compile_gate(m, n, k, experts=1, save_pre=True):
    cfg = pingpong_config(fp4=True, tile_k=128)

    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def vector(t, n):
        return cute.runtime.make_fake_tensor(t, (n,), stride=(1,), assumed_align=4)

    kernel = Gate(NVFP4Problem(m, n, k), cfg, outer_factor_mode="pair", experts=experts)
    # Leave room for both private exchanges in the native K128 pipeline.
    kernel.ab_stage = 3
    kernel.save_pre = save_pre
    m *= experts
    return cute.compile(
        kernel,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, experts * n, k),
        _fake_nvfp4_scales(m, k, cfg),
        _fake_nvfp4_scales(experts * n, k, cfg),
        matrix(BFloat16, m, n) if save_pre else matrix(BFloat16, 1, 8),
        (
            vector(Float32, 2),
            vector(Float32, m),
            vector(Uint8, m * n // 4),
            vector(Uint8, m * n // 32),
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
