"""Current-step dense SiTU peaks and factors, including row equalization."""

from dataclasses import dataclass

import cutlass
from cutlass import Float8E4M3FN, Float32, Int32, Uint8, Uint32, cute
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
    experts: int = 1
    fixed_weight_scale: bool = False
    frozen: bool = False
    published: bool = False

    @property
    def compact(self):
        return self.experts > 1 and self.aligned

    @property
    def chunk(self):
        # Published buffers contain one BF16 maximum per 128 weights.
        return 256 if self.published else 2048

    @property
    def weights_per_chunk(self):
        return self.chunk * (128 if self.published else 1)

    @property
    def gate_chunks(self):
        rows = 2 * self.h * self.experts
        return rows * self.k // self.weights_per_chunk if self.compact else rows

    @property
    def weight_chunks(self):
        if self.fixed_weight_scale:
            return 0
        down = self.o * self.h // self.weights_per_chunk if self.compact else self.o
        return self.gate_chunks + down

    @cute.jit
    def __call__(self, x, args, m: Int32, width: Int32, stream):
        gu, down, r, ones, partial, factors = args
        self.rows(x, gu, down, r, ones, partial, m).launch(
            grid=((m + self.weight_chunks) // 4, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )
        self.finish(partial, factors, m, ones).launch(
            grid=(1 if self.fixed_weight_scale else 3, 1, 1),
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

    @cute.jit
    def equalize(self, peak, row, r):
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
            adjusted = nvvm.inline_ptx_hl(
                "div.full.f32 {$w0}, {$r0}, {$r1};",
                write_only_types=[Float32],
                read_only_args=[peak, eq],
            )
        else:
            adjusted = nvvm.inline_ptx_hl(
                "div.rn.f32 {$w0}, {$r0}, {$r1};",
                write_only_types=[Float32],
                read_only_args=[peak, eq],
            )

        return adjusted

    @cute.jit
    def input_row(self, x, row, lane, r, partial):
        peak = self.peak(x, row, self.k)
        if lane == 0:
            partial[row] = self.equalize(peak, row, r)

    @cute.kernel
    def rows(self, x, gu, down, r, ones, partial, m: Int32):
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        if row < m:
            self.input_row(x, row, lane, r, partial)
        elif cutlass.const_expr(self.compact):
            # Weights only need two global maxima. Scan contiguous BF16
            # chunks across rows in reverse order so the start of gate/up
            # is still hot when the forward pack begins. Full 128 x 128
            # tiles ensure both partial ranges are multiples of eight.
            pos = self.weight_chunks - 1 - (row - m)
            peak = Float32(0)
            if pos < self.gate_chunks:
                peak = self.peak(gu, pos, self.chunk)
            else:
                peak = self.peak(down, pos - self.gate_chunks, self.chunk)
            if lane == 0:
                partial[m + pos] = peak
            # At least 128 values per weight row, so one warp covers
            # at most 16 rows. Populate the original row-scale ABI.
            if cutlass.const_expr(not self.published):
                i = pos * 32 + lane
                if i < 2 * self.h * self.experts + self.o:
                    ones[i] = Float32(1)
        else:
            peak = Float32(0)
            if row < m + 2 * self.h * self.experts:
                peak = self.peak(gu, row - m, self.k)
            else:
                peak = self.peak(down, row - m - 2 * self.h * self.experts, self.h)
            if lane == 0:
                ones[row - m] = Float32(1)
                partial[row] = peak

    @cute.kernel
    def finish(self, partial, factors, m: Int32, weight_factors):
        idx = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lo, hi = Int32(0), m
        if idx == 1:
            lo, hi = m, m + self.gate_chunks
        if idx == 2:
            lo, hi = m + self.gate_chunks, m + self.weight_chunks
        result = _block_max(partial, lo, hi)
        if tid == 0:
            peak = cute.arch.fmax(result.bitcast(Float32), Float32(1e-20), nan=True)
            # Keep the two GEMM factor pairs adjacent, including the
            # constant outer scale of the quantized SiTU output.
            if cutlass.const_expr(self.frozen):
                factors[0] = peak * Float32(1 / 1536)
                factors[1] = weight_factors[0]
                factors[2] = Float32(1 / 16)
                factors[3] = weight_factors[1]
            elif cutlass.const_expr(self.fixed_weight_scale):
                # Only X requires a reduction. The block scales are still
                # selected from both E4M3 grids by the square weight pack.
                factors[0] = peak * Float32(1 / 1536)
                factors[1] = Float32(1 / 1024)
                factors[2] = Float32(1 / 16)
                factors[3] = Float32(1 / 1024)
            elif idx == 2:
                factors[2] = Float32(1 / 16)
                factors[3] = peak * Float32(1 / 1536)
            else:
                factors[idx] = peak * Float32(1 / 1536)


class PairedInputPeaks(Peaks):
    """Scan back toward the first rows consumed by the forward pack."""

    @cute.jit
    def __call__(self, x, args, m: Int32, width: Int32, stream):
        r, outer, partial, factors = args
        self.pairs(x, r, partial, m).launch(
            grid=(m // 8, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(partial, factors, m // 2, outer).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def pairs(self, x, r, partial, m: Int32):
        pair = m // 2 - 1 - (cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx())
        # Store both FP32 equalizers. Only the final max reduction needs
        # fewer inputs. Keep the same nonnegative bit ordering for NaNs.
        bits = Int32(0)
        for i in cutlass.range_constexpr(2):
            row = pair * 2 + i
            peak = self.peak(x, row, self.k)
            if cute.arch.lane_idx() == 0:
                value = self.equalize(peak, row, r)
                bits = cutlass.max(bits, value.bitcast(Int32) & 0x7FFFFFFF)
        if cute.arch.lane_idx() == 0:
            partial[pair] = bits.bitcast(Float32)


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


@dataclass(frozen=True)
class DownPeaks:
    """Compute the three independent hidden-backward scaling factors together."""

    codes: int
    slots: int
    aligned = True
    peak = Peaks.peak

    @cute.jit
    def __call__(self, x, args, rows: Int32, cols: Int32, stream):
        w, z, weights, partial, out = args
        total = rows + cols + self.codes // 128 + self.slots // 128
        self.scan(x, w, z, weights, partial, rows, cols).launch(
            grid=((total + 3) // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(partial, out, rows, cols).launch(
            grid=(3, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def scan(self, x, w, z, weights, partial, rows: Int32, cols: Int32):
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        last = rows + cols + self.codes // 128
        value = Float32(0)
        if row < rows:
            value = self.peak(x, row, 256)
        elif row < rows + cols:
            value = self.peak(w, row - rows, 256)
        elif row < last:
            bits = nvvm.inline_ptx_hl(
                "ld.global.b32 {$w0}, [{$r0}];",
                write_only_types=[Int32],
                read_only_args=[z.iterator + (row - rows - cols) * 128 + lane * 4],
            )
            high = Int32(0)
            for j in cutlass.range_constexpr(4):
                high = cutlass.max(high, (bits >> (j * 8)) & 255)
            value = _warp_max(high).to(Float32)
        elif row < last + self.slots // 128:
            words = nvvm.inline_ptx_hl(
                "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Int32] * 4,
                read_only_args=[weights.iterator + (row - last) * 128 + lane * 4],
            )
            high = Int32(0)
            for j in cutlass.range_constexpr(4):
                high = cutlass.max(high, words[j] & 0x7FFFFFFF)
            value = _warp_max(high).bitcast(Float32)
        if (lane == 0) & (row < last + self.slots // 128):
            partial[row] = value

    @cute.kernel
    def finish(self, partial, out, rows: Int32, cols: Int32):
        idx = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        if idx < 2:
            lo, hi = Int32(0), rows
            if idx == 1:
                lo, hi = rows, rows + cols
            bits = _block_max(partial, lo, hi)
            if tid == 0:
                out[idx] = bits.bitcast(Float32)
        else:
            # The two maxima are independent. Read the short weight tail
            # with scalar loads so one 128-slot tile is also legal.
            start = rows + cols
            last = start + self.codes // 128
            peak = Int32(0)
            for j in cutlass.range(start + tid, last, 256):
                peak = cutlass.max(peak, partial[j].to(Int32))
            weight = Int32(0)
            for j in cutlass.range(last + tid, last + self.slots // 128, 256):
                weight = cutlass.max(weight, partial[j].bitcast(Int32))
            peak = _warp_max(peak)
            weight = _warp_max(weight)
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout(16)
            )
            if tid % 32 == 0:
                scratch[tid // 32] = peak
                scratch[tid // 32 + 8] = weight
            cute.arch.sync_threads()
            peak = _warp_max(scratch[tid % 8])
            weight = _warp_max(scratch[tid % 8 + 8])
            if tid == 0:
                zmax = Uint8(peak).bitcast(Float8E4M3FN).to(Float32)
                bound = (
                    zmax
                    * weight.bitcast(Float32)
                    * Float32(6 * 12 / (16 * 4 * 448 * 32))
                )
                out[2] = cute.arch.fmax(bound, Float32(1e-20), nan=True)
