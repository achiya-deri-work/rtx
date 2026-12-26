"""H128 square weights and balanced scatter after current maxima are known."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden_peaks import Peaks, _warp_max
from .situ_grouped_scatter import WarpScatter
from .situ_square_weights import StreamingSquareWeights


@dataclass(frozen=True)
class PublishedGrid:
    """One 64×64 tile or sixteen 256-channel token slices per CTA.

    Down weights are often the most recently updated BF16 bank. Visit
    them first, then gate/up, then scatter. CTA ranges have no dependencies.
    Reversing traversal affects neither layout nor the stochastic draws.
    """

    gate: StreamingSquareWeights
    down: StreamingSquareWeights
    scatter: WarpScatter
    down_blocks: int
    reverse: bool
    early_quarters: int = 4

    @property
    def early(self):
        return self.down_blocks * self.early_quarters // 4

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, m).launch(
            grid=(self.early + 2 * self.down_blocks + m * k // 4096, 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        g, w, r, f = args[:4]
        i = cute.arch.block_idx()[0]
        count = self.down_blocks
        if i >= (self.early + 2 * count):
            warp = (i - (self.early + 2 * count)) * 16 + cute.arch.warp_idx()
            self.scatter.scatter_warp(x, (f, r, *args[14:]), m, warp)
        elif i < self.early:
            block = i
            if cutlass.const_expr(self.reverse):
                block = count - 1 - i
            self.down.pack_block(w, args[9:14], block)
        else:
            block = i - self.early
            if cutlass.const_expr(self.reverse):
                block = (self.early + 2 * count) - 1 - i
            self.gate.pack_block(g, args[4:9], block)


@dataclass(frozen=True)
class PublishedTail:
    """Disjoint suffix of the down grid. Every CTA writes both layouts."""

    down: StreamingSquareWeights
    blocks: int
    early: int
    reverse: bool

    @cute.jit
    def __call__(self, w, args, m, k, stream):
        self.late(w, args).launch(
            grid=(self.blocks - self.early, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def late(self, w, args):
        block = cute.arch.block_idx()[0] + self.early
        if cutlass.const_expr(self.reverse):
            block = self.blocks - 1 - block
        self.down.pack_block(w, args, block)


@dataclass(frozen=True)
class PackedPeaks(Peaks):
    @cute.jit
    def peak(self, src, row, width: cutlass.Constexpr):
        lane = cute.arch.lane_idx()
        peak = Uint32(0)
        for i in cutlass.range_constexpr(width // 256):
            words = nvvm.inline_ptx_hl(
                "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Uint32] * 4,
                read_only_args=[src.iterator + row * width + i * 256 + lane * 8],
            )
            for j in cutlass.range_constexpr(4):
                magnitude = words[j] & Uint32(0x7FFF7FFF)
                if cutlass.const_expr(i == 0 and j == 0):
                    peak = magnitude
                else:
                    peak = nvvm.inline_ptx_hl(
                        "max.u16x2 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Uint32],
                        read_only_args=[peak, magnitude],
                    )
        bits = cutlass.max(Int32(peak) & 0xFFFF, Int32(peak) >> 16) << 16
        return _warp_max(bits).bitcast(Float32)


@dataclass(frozen=True)
class PublishedReduction:
    """Reduce magnitude pairs in registers and publish a maximum per CTA.

    The caller supplies zeroed factors. A single grid can cover all three
    reductions or the input and weight grids can write disjoint factors.
    """

    peaks: PackedPeaks
    part: str
    warps: int

    def __post_init__(self):
        if (
            self.part not in ("joint", "input", "bank")
            or self.warps not in (4, 16)
            or (self.peaks.k, self.peaks.experts) != (512, 32)
            or not self.peaks.published
        ):
            raise ValueError("Expected 4 or 16 warps and published E32 D512 peaks")

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.scan(x, args, m).launch(
            grid=(m // self.warps, 1, 1), block=(32 * self.warps, 1, 1), stream=stream
        )

    @cute.kernel
    def scan(self, x, args, m: Int32):
        gp, wp, r, factors = args
        row = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        dst = Int32(0)
        peak = Float32(0)
        n = m
        if cutlass.const_expr(self.part != "input"):
            n = m - self.peaks.weight_chunks
        if row < n:
            value = self.peaks.peak(x, row, 512)
            if lane == 0:
                peak = self.peaks.equalize(value, row, r)
        else:
            pos = row - n
            if pos < self.peaks.gate_chunks:
                dst = Int32(1)
                peak = self.peaks.peak(gp, pos, 256)
            else:
                dst = Int32(3)
                peak = self.peaks.peak(wp, pos - self.peaks.gate_chunks, 256)
            if pos == 0 and lane == 0:
                factors[2] = Float32(1 / 16)
        # All three ranges start on CTA boundaries. Scaling and clamping are
        # monotone on nonnegative magnitudes, including the all-zero bank.
        partial = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(self.warps)
        )
        if lane == 0:
            partial[cute.arch.warp_idx()] = peak.bitcast(Int32)
        cute.arch.sync_threads()
        bits = _warp_max(partial[lane % self.warps])
        if cute.arch.thread_idx()[0] == 0:
            f = cute.arch.fmax(
                bits.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            nvvm.inline_ptx_hl(
                "red.global.max.u32 [{$r0}], {$r1};",
                read_only_args=[factors.iterator + dst, f.bitcast(Int32)],
            )
