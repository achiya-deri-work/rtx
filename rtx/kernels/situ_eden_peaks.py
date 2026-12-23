"""Current-step dense SiTU peaks and factors, including row equalization."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm


@cute.jit
def _warp_max(bits):
    # Nonnegative FP32 bit patterns are ordered, including NaNs above +inf.
    return nvvm.redux_sync(bits, nvvm.ReductionKind.MAX, Int32(-1))


@dataclass(frozen=True)
class Peaks:
    k: int
    h: int
    o: int
    alpha: float
    compiled: bool
    aligned: bool

    @cute.jit
    def __call__(self, x, args, m: Int32, width: Int32, stream):
        gu, down, r, ones, partial, factors = args
        self.rows(x, gu, down, r, ones, partial, m).launch(
            grid=((m + 2 * self.h + self.o) // 4, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )
        self.finish(partial, factors, m).launch(
            grid=(3, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def peak(self, src, row, width: cutlass.Constexpr):
        lane = cute.arch.lane_idx()
        bits = Int32(0)
        if cutlass.const_expr(self.aligned):
            for i in cutlass.range(0, (width + 255) // 256, unroll=4):
                col = i * 256 + lane * 8
                if col < width:
                    words = nvvm.inline_ptx_hl(
                        "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                        write_only_types=[Uint32] * 4,
                        read_only_args=[src.iterator + row * width + col],
                    )
                    for j in cutlass.range_constexpr(4):
                        word = Int32(words[j])
                        bits = cutlass.max(bits, word & 0x7FFF)
                        bits = cutlass.max(bits, (word >> 16) & 0x7FFF)
            bits = bits << 16
        else:
            for i in cutlass.range(0, width // 32, unroll=4):
                v = src[row * width + i * 32 + lane].to(Float32)
                bits = cutlass.max(bits, v.bitcast(Int32) & 0x7FFFFFFF)
        return _warp_max(bits).bitcast(Float32)

    @cute.kernel
    def rows(self, x, gu, down, r, ones, partial, m: Int32):
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        if row < m:
            peak = self.peak(x, row, self.k)
            if lane == 0:
                eq = Float32(1)
                if cutlass.const_expr(self.alpha != 0):
                    eq = cute.arch.fmin(
                        cute.arch.fmax(peak, Float32(2**-12), nan=True),
                        Float32(2**12),
                        nan=True,
                    )
                    if cutlass.const_expr(self.alpha == 0.5):
                        eq = nvvm.inline_ptx_hl(
                            "sqrt.rn.f32 {$w0}, {$r0};",
                            write_only_types=[Float32],
                            read_only_args=[eq],
                        )
                r[row] = eq
                # Match the original pointwise division in each execution path.
                if cutlass.const_expr(self.compiled):
                    partial[row] = nvvm.inline_ptx_hl(
                        "div.full.f32 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Float32],
                        read_only_args=[peak, eq],
                    )
                else:
                    partial[row] = nvvm.inline_ptx_hl(
                        "div.rn.f32 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Float32],
                        read_only_args=[peak, eq],
                    )
        else:
            peak = Float32(0)
            if row < m + 2 * self.h:
                peak = self.peak(gu, row - m, self.k)
            else:
                peak = self.peak(down, row - m - 2 * self.h, self.h)
            if lane == 0:
                ones[row - m] = Float32(1)
                partial[row] = peak

    @cute.kernel
    def finish(self, partial, factors, m: Int32):
        idx = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lo, hi = Int32(0), m
        if idx == 1:
            lo, hi = m, m + 2 * self.h
        if idx == 2:
            lo, hi = m + 2 * self.h, m + 2 * self.h + self.o
        result = _block_max(partial, lo, hi)
        if tid == 0:
            peak = cute.arch.fmax(result.bitcast(Float32), Float32(1e-20), nan=True)
            # Keep the two GEMM factor pairs adjacent, including the
            # constant outer scale of the quantized SiTU output.
            if idx == 2:
                factors[2] = Float32(1 / 16)
                factors[3] = peak * Float32(1 / 1536)
            else:
                factors[idx] = peak * Float32(1 / 1536)


@cute.jit
def _block_max(partial, lo, hi):
    # Each input has a multiple of four FP32 partials.
    tid = cute.arch.thread_idx()[0]
    scratch = cutlass.memory.SmemAllocator().allocate_tensor(Int32, cute.make_layout(8))
    bits = Int32(0)
    for i in cutlass.range(lo + 4 * tid, hi, 1024, unroll=4):
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Int32] * 4,
            read_only_args=[partial.iterator + i],
        )
        for j in cutlass.range_constexpr(4):
            bits = cutlass.max(bits, words[j] & 0x7FFFFFFF)
    bits = _warp_max(bits)
    if tid % 32 == 0:
        scratch[tid // 32] = bits
    cute.arch.sync_threads()
    return _warp_max(scratch[tid % 8])


@dataclass(frozen=True)
class GradientPeaks:
    # Both corrected BF16 scale arrays are nonnegative and equally sized.
    aligned = True
    peak = Peaks.peak

    @cute.jit
    def __call__(self, x, args, groups: Int32, width: Int32, stream):
        w, partial, out = args
        self.scan(x, w, partial, groups).launch(
            grid=(groups // 2, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(partial, out, groups).launch(
            grid=(2, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def scan(self, x, w, partial, groups: Int32):
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        peak = Float32(0)
        if row < groups:
            peak = self.peak(x, row, 256)
        else:
            peak = self.peak(w, row - groups, 256)
        if cute.arch.lane_idx() == 0:
            partial[row] = peak

    @cute.kernel
    def finish(self, partial, out, groups: Int32):
        idx = cute.arch.block_idx()[0]
        bits = _block_max(partial, idx * groups, (idx + 1) * groups)
        if cute.arch.thread_idx()[0] == 0:
            out[idx] = bits.bitcast(Float32)
