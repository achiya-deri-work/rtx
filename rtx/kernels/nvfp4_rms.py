"""One warp per RMSNorm row, with a BF16 router output and token-order NVFP4."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4QuantConfig
from .mxfp8_saved import load_bf4, store_bf4
from .nvfp4_quant import NVFP4QuantKernel


@dataclass(frozen=True)
class RMSPack(NVFP4QuantKernel):
    width: int
    eps: float
    warps: int = 4
    config = NVFP4QuantConfig()

    @cute.jit
    def __call__(self, x, args, rows: Int32, d: Int32, stream):
        self.kernel(x, *args, rows).launch(
            grid=(cute.ceil_div(rows, self.warps), 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, gamma, outer, z, packed, scales, inv, rows: Int32):
        lane = cute.arch.lane_idx()
        row = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        if row < rows:
            # Match the D768 Inductor reduction. Each lane owns three
            # eight-element chunks. Sum even and odd squares separately.
            buf = cute.make_rmem_tensor((6, 4), Float32)
            sums = cute.make_rmem_tensor((3, 2), Float32)
            for i in cutlass.range_constexpr(3):
                for half in cutlass.range_constexpr(2):
                    vals = load_bf4(x, row * self.width + i * 256 + lane * 8 + half * 4)
                    for j in cutlass.range_constexpr(4):
                        buf[i * 2 + half, j] = vals[j]
                for j in cutlass.range_constexpr(2):
                    a, b = buf[i * 2, j], buf[i * 2, j + 2]
                    c, d = buf[i * 2 + 1, j], buf[i * 2 + 1, j + 2]
                    sums[i, j] = (a * a + b * b) + (c * c + d * d)
            ss = ((sums[0, 0] + sums[1, 0]) + sums[2, 0]) + (
                (sums[0, 1] + sums[1, 1]) + sums[2, 1]
            )
            for i in cutlass.range_constexpr(5):
                ss += cute.arch.shuffle_sync_bfly(ss, 16 >> i)
            r = cute.math.rsqrt(
                ss * Float32(1.0 / self.width) + Float32(self.eps), fastmath=True
            )
            if lane == 0:
                inv[row] = r
            factor = outer[0]
            peaks = cute.make_rmem_tensor((6,), Int32)
            for i in cutlass.range_constexpr(6):
                col = (i // 2) * 256 + lane * 8 + (i % 2) * 4
                base = row * self.width + col
                w = nvvm.inline_ptx_hl(
                    "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Float32] * 4,
                    read_only_args=[gamma.iterator + col],
                )
                v = cute.make_rmem_tensor((4,), Float32)
                top = Int32(0)
                for j in cutlass.range_constexpr(4):
                    v[j] = Float32(BFloat16((buf[i, j] * r) * w[j]))
                    top = cutlass.max(top, v[j].bitcast(Int32) & 0x7FFFFFFF)
                store_bf4(z, base, v)
                peaks[i] = top
                for j in cutlass.range_constexpr(4):
                    buf[i, j] = v[j]
            for i in cutlass.range_constexpr(3):
                base = row * self.width + i * 256 + lane * 8
                top = cutlass.max(peaks[i * 2], peaks[i * 2 + 1])
                top = cutlass.max(top, cute.arch.shuffle_sync_bfly(top, 1))
                scale = self._e4m3_scale(top.bitcast(Float32) / (Float32(6.0) * factor))
                if lane % 2 == 0:
                    scales[base // 16] = scale.bitcast(Uint8)
                mul = self._block_reciprocal(scale, factor)
                code = Uint32(0)
                for j in cutlass.range_constexpr(4):
                    idx = i * 2 + j // 2
                    off = (j % 2) * 2
                    pair = self._quantize_pair(
                        buf[idx, off] * mul, buf[idx, off + 1] * mul
                    )
                    code = code | (Uint32(pair) << (8 * j))
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[packed.iterator + base // 2, code],
                )
