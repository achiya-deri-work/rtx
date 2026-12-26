"""Cast a pair of FP32 SiTU masters and optionally reduce their rounded magnitudes."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden_peaks import _block_max, _warp_max


@dataclass(frozen=True)
class WeightCast:
    """Two gate/up chunks for every down chunk. Both banks are contiguous.

    A warp owns rounds x 256 elements. Lane j casts FP32 elements 8j..8j+7
    in each round, stores four packed words, then combines the even and odd
    BF16 maxima separately. All chunks are full. A separate CTA per bank
    consumes the partials after the cast completes on the same stream.
    """

    rounds: int
    peaks: bool
    reverse: bool = True

    @cute.jit
    def __call__(self, g, args, n: Int32, width: Int32, stream):
        w, bg, bw, partial, factors = args
        self.cast(g, w, bg, bw, partial, n).launch(
            grid=(3 * n // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        if cutlass.const_expr(self.peaks):
            self.finish(partial, factors, n).launch(
                grid=(2, 1, 1), block=(256, 1, 1), stream=stream
            )

    @cute.jit
    def block(self, src, dst, row):
        lane = cute.arch.lane_idx()
        peak = Uint32(0)
        for i in cutlass.range_constexpr(self.rounds):
            offset = (row * self.rounds + i) * 256 + lane * 8
            words = nvvm.inline_ptx_hl(
                "ld.global.v8.f32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                write_only_types=[Float32] * 8,
                read_only_args=[src.iterator + offset],
            )
            data = cute.make_rmem_tensor(4, Uint32)
            for j in cutlass.range_constexpr(4):
                data[j] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                    write_only_types=[Uint32],
                    read_only_args=[words[2 * j], words[2 * j + 1]],
                )
                if cutlass.const_expr(self.peaks):
                    magnitude = data[j] & Uint32(0x7FFF7FFF)
                    if cutlass.const_expr(i == 0 and j == 0):
                        peak = magnitude
                    else:
                        peak = nvvm.inline_ptx_hl(
                            "max.u16x2 {$w0}, {$r0}, {$r1};",
                            write_only_types=[Uint32],
                            read_only_args=[peak, magnitude],
                        )
            nvvm.inline_ptx_hl(
                "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[
                    dst.iterator + offset,
                    data[0],
                    data[1],
                    data[2],
                    data[3],
                ],
            )
        return cutlass.max(Int32(peak) & 0xFFFF, Int32(peak) >> 16) << 16

    @cute.kernel
    def cast(self, g, w, bg, bw, partial, n: Int32):
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        if cutlass.const_expr(self.reverse):
            row = 3 * n - 1 - row
        value = Int32(0)
        if row < 2 * n:
            value = self.block(g, bg, row)
        else:
            value = self.block(w, bw, row - 2 * n)
        if cutlass.const_expr(self.peaks):
            peak = _warp_max(value)
            if cute.arch.lane_idx() == 0:
                partial[row] = peak.bitcast(Float32)

    @cute.kernel
    def finish(self, partial, factors, n: Int32):
        bank = cute.arch.block_idx()[0]
        bits = _block_max(partial, 2 * bank * n, (2 + bank) * n)
        if cute.arch.thread_idx()[0] == 0:
            peak = cute.arch.fmax(bits.bitcast(Float32), Float32(1e-20), nan=True)
            factors[bank] = peak * Float32(1 / 1536)


@dataclass(frozen=True)
class UpdateFactors:
    """Consume a contiguous buffer of 2n gate/up and n down FP32 maxima."""

    @cute.jit
    def __call__(self, partial, args, n: Int32, width: Int32, stream):
        self.finish(partial, args[0], n).launch(
            grid=(2, 1, 1), block=(256, 1, 1), stream=stream
        )

    finish = WeightCast.finish
