"""Logical row padding and warp-local scale reduction for frozen H128 pools."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import Codec
from .situ_eden_peaks import Peaks, _warp_max


@dataclass(frozen=True)
class ShortInput(Codec):
    peaks: Peaks
    padded: int
    threads: int = 128
    coalesced: bool = False
    square = False

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        r, partial, q, s, factors = args[:5]
        self.rows(x, r, partial, n).launch(
            grid=(self.padded // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.pack(x, r, partial, q, s, factors, args[5:], n).launch(
            grid=(self.padded * self.peaks.k // (8 * self.threads), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def rows(self, x, r, partial, n):
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        peak = Float32(0)
        if row < n:
            peak = self.peaks.peak(x, row, self.peaks.k)
        if cute.arch.lane_idx() == 0:
            partial[row] = self.peaks.equalize(peak, row, r)

    @cute.kernel
    def pack(self, x, r, partial, q, s, factors, banks, n):
        lane = cute.arch.lane_idx()
        warp = cute.arch.block_idx()[0] * (self.threads // 32) + cute.arch.warp_idx()
        k = self.peaks.k
        # The first grid finished writing all row peaks. Each warp can
        # independently recover the same outer factor without a grid barrier.
        high = Int32(0)
        for i in cutlass.range_constexpr(self.padded // 128):
            words = nvvm.inline_ptx_hl(
                "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Int32] * 4,
                read_only_args=[partial.iterator + 128 * i + 4 * lane],
            )
            for j in cutlass.range_constexpr(4):
                high = cutlass.max(high, words[j] & 0x7FFFFFFF)
        peak = cute.arch.fmax(
            _warp_max(high).bitcast(Float32), Float32(1e-20), nan=True
        )
        outer = peak * Float32(1 / 1536)
        if (warp == 0) & (lane == 0):
            for b in cutlass.range_constexpr(len(banks)):
                factors[b * 4] = outer
                factors[b * 4 + 1] = banks[b][0]
                factors[b * 4 + 2] = Float32(1 / 16)
                factors[b * 4 + 3] = banks[b][1]

        if cutlass.const_expr(self.coalesced):
            tile = warp // 64
            row = tile // (k // 128) * 128 + warp // 2 % 32 + lane % 16 // 4 * 32
            col = (
                tile % (k // 128) * 128 + warp % 2 * 64 + lane % 4 * 16 + lane // 16 * 8
            )
        else:
            idx = warp * 256 + lane % 16 * 16 + lane // 16 * 8
            row, col = idx // k, idx % k
        values = cute.make_rmem_tensor(8, Float32)
        values.fill(Float32(0))
        if row < n:
            eq = r[row]
            if cutlass.const_expr(self.peaks.aligned):
                data = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[x.iterator + row * k + col],
                )
                for j in cutlass.range_constexpr(4):
                    values[2 * j] = Float32(Uint16(data[j]).bitcast(BFloat16)) / eq
                    values[2 * j + 1] = (
                        Float32(Uint16(data[j] >> 16).bitcast(BFloat16)) / eq
                    )
            else:
                for j in cutlass.range_constexpr(8):
                    values[j] = Float32(x[row * k + col + j]) / eq
        self.forward_store(values, outer, q, s, row, col, k, True)
