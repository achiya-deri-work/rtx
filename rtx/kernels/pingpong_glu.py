"""Register SwiGLU epilogue for ping-pong GEMM with interleaved gate/up rows."""

import cutlass
from cutlass import Float8E4M3FN, Float32, Int16, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mxfp8_fwd import MXFP8LinearFwdKernel
from .mxfp8_glu import MXFP8GLUKernel
from .mxfp8_moe_glu_epilogue import _fragment_ownership
from .pingpong import PingPongGemm


class PingPongGLU(PingPongGemm):
    glu = True
    _activate = MXFP8GLUKernel._activate
    _sigmoid = MXFP8GLUKernel._sigmoid
    _warp_amax = MXFP8LinearFwdKernel._warp_amax
    _scale_from_amax = MXFP8LinearFwdKernel._scale_from_amax

    def __init__(
        self, problem, config, activation="silu", output_format="mxfp8", *, experts=1
    ):
        from ..configs.glu import MXFP8GLUGemmConfig
        from ..configs.pingpong import pingpong_config

        if not isinstance(config, MXFP8GLUGemmConfig):
            raise TypeError("ping-pong GLU requires a GLU configuration")
        if activation not in ("silu", "gelu", "relu"):
            raise ValueError("activation must be silu, gelu, or relu")
        reason = config.rejection(problem)
        if reason or config.mma_schedule != "pingpong" or output_format != "mxfp8":
            raise ValueError(reason or "invalid ping-pong GLU configuration")
        super().__init__(
            problem, pingpong_config(layout=config.scale_layout), experts=experts
        )
        self.config = config
        self.activation = activation

    def _setup_groups(self):
        self.groups, self.lanes = _fragment_ownership(self.tiled_mma, 128, 128, 2, 4)

    @cute.jit
    def store_glu(self, acc, coords, out, scales, tile, wg, partials):
        # The two column warps each own half a 32-channel scale block.
        # Synchronize only this 128-thread group. The other is doing MMA.
        lane = cute.arch.lane_idx()
        part = (cute.arch.warp_idx() // 2) % 2
        values = cute.make_rmem_tensor((cute.size(acc) // 2,), Float32)
        maxima = cute.make_rmem_tensor((len(self.groups),), Float32)
        for group in cutlass.range_constexpr(len(self.groups)):
            indices = self.groups[group]
            row, col = coords[indices[0]]
            maximum = Float32(0)
            for j in cutlass.range_constexpr(len(indices)):
                idx = indices[j]
                value = self._activate(acc[idx]) * acc[idx + 1]
                values[idx // 2] = value
                maximum = cute.arch.fmax(maximum, cute.abs(value), nan=True)
            maximum = self._warp_amax(maximum, self.lanes, lane)
            maxima[group] = maximum
            if lane % self.lanes == 0:
                partials[wg * 512 + row * 4 + (col // 64) * 2 + part] = maximum

        cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)
        for group in cutlass.range_constexpr(len(self.groups)):
            indices = self.groups[group]
            row, col = coords[indices[0]]
            other = partials[wg * 512 + row * 4 + (col // 64) * 2 + (part ^ 1)]
            scale, inv = self._scale_from_amax(
                cute.arch.fmax(maxima[group], other, nan=True)
            )
            r = tile[0] * 128 + row
            for j in cutlass.range_constexpr(len(indices) // 2):
                a, b = indices[2 * j], indices[2 * j + 1]
                packed = nvvm.inline_ptx_hl(
                    "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Int16],
                    read_only_args=[values[b // 2] * inv, values[a // 2] * inv],
                )
                out[r, tile[1] * 64 + coords[a][1] // 2, tile[2]] = Uint8(
                    packed & 255
                ).bitcast(Float8E4M3FN)
                out[r, tile[1] * 64 + coords[b][1] // 2, tile[2]] = Uint8(
                    (packed >> 8) & 255
                ).bitcast(Float8E4M3FN)
            if part == 0 and lane % self.lanes == 0:
                scales[tile[2] * self.m + r, tile[1] * 2 + col // 64] = scale.bitcast(
                    Uint8
                )
        cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)
