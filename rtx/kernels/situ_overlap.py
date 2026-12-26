"""Mix square packing with a reverse scan of the following bank."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Int64, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden_peaks import Peaks, _block_max, _warp_max
from .situ_grouped_scatter import WarpScatter
from .situ_square_weights import SquareWeights


@dataclass(frozen=True)
class Overlap:
    """Scan one bank, then mix its pack CTAs with the next scan.

    The scan writes one FP32 maximum per warp into disjoint ranges.
    The first and second factors are finalized in separate launches.
    Each packing CTA consumes only the factor already reduced.
    """

    direct = False
    joint = False

    gate: SquareWeights
    down: SquareWeights
    peaks: Peaks
    tokens: int
    first_gate: bool
    late_x: bool
    chunk: int

    @property
    def n(self):
        return self.peaks.o * 128 // self.chunk

    @property
    def first_count(self):
        return self.n * (2 if self.first_gate else 1)

    @property
    def second_count(self):
        return self.n * (1 if self.first_gate else 2)

    @property
    def packs(self):
        return self.first_count * self.chunk // 4096

    @property
    def mixed(self):
        return (self.second_count + (self.tokens if self.late_x else 0)) // 16

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        g, d, r, f, p = args[:5]
        shape = (self.first_count + (0 if self.late_x else self.tokens)) // 4
        self.scan(x, g, d, r, p).launch(
            grid=(shape, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(p, f, True).launch(
            grid=(1 if self.late_x else 2, 1, 1), block=(256, 1, 1), stream=stream
        )
        self.overlap(x, args).launch(
            grid=(self.mixed + self.packs, 1, 1), block=(512, 1, 1), stream=stream
        )
        if cutlass.const_expr(not self.direct):
            self.finish(p, f, False).launch(
                grid=(2 if self.late_x else 1, 1, 1), block=(256, 1, 1), stream=stream
            )
        if cutlass.const_expr(self.joint):
            self.pack_scatter(x, args, m).launch(
                grid=(
                    self.second_count * self.chunk // 4096
                    + self.tokens * self.peaks.k // 4096,
                    1,
                    1,
                ),
                block=(512, 1, 1),
                stream=stream,
            )
        elif cutlass.const_expr(self.first_gate):
            self.down.kernel(d, args[10:15]).launch(
                grid=(self.n * self.chunk // 4096, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )
        else:
            self.gate.kernel(g, args[5:10]).launch(
                grid=(2 * self.n * self.chunk // 4096, 1, 1),
                block=(512, 1, 1),
                stream=stream,
            )

    @cute.jit
    def read(
        self,
        x,
        w,
        r,
        p,
        idx,
        start: cutlass.Constexpr,
        count: cutlass.Constexpr,
        with_x: cutlass.Constexpr,
    ):
        lane = cute.arch.lane_idx()
        limit = self.tokens if with_x else 0
        if idx < limit:
            self.peaks.input_row(x, idx, lane, r, p)
        else:
            pos = count - 1 - (idx - limit)
            peak = self.peaks.peak(w, pos, self.chunk)
            if lane == 0:
                offset = 0 if self.direct else self.tokens
                p[offset + start + pos] = peak

    @cute.kernel
    def scan(self, x, g, d, r, p):
        i = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        if cutlass.const_expr(self.first_gate):
            self.read(x, g, r, p, i, 0, self.first_count, not self.late_x)
        else:
            self.read(x, d, r, p, i, 0, self.first_count, not self.late_x)

    @cute.jit
    def partition(self, block, count: cutlass.Constexpr, total: cutlass.Constexpr):
        if cutlass.const_expr(total * count >= 2**31):
            a = Int32(Int64(block) * count // total)
            b = Int32(Int64(block + 1) * count // total)
        else:
            a = block * count // total
            b = (block + 1) * count // total
        return a, b

    @cute.kernel
    def overlap(self, x, args):
        g, d, r, _, p = args[:5]
        block = cute.arch.block_idx()[0]
        # The cumulative number of scan CTAs changes by zero or one.
        # This partitions the grid without a queue or any cross-CTA barrier.
        total = self.mixed + self.packs
        a, b = self.partition(block, self.mixed, total)
        if a != b:
            i = a * 16 + cute.arch.warp_idx()
            if cutlass.const_expr(self.direct):
                if cutlass.const_expr(self.first_gate):
                    self.publish(x, d, r, args[3], i, 3)
                else:
                    self.publish(x, g, r, args[3], i, 1)
            elif cutlass.const_expr(self.first_gate):
                self.read(
                    x, d, r, p, i, self.first_count, self.second_count, self.late_x
                )
            else:
                self.read(
                    x, g, r, p, i, self.first_count, self.second_count, self.late_x
                )
        else:
            if cutlass.const_expr(self.first_gate):
                self.gate.pack_block(g, args[5:10], block - a)
            else:
                self.down.pack_block(d, args[10:15], block - a)

    @cute.kernel
    def finish(self, p, f, first: cutlass.Constexpr):
        start = self.tokens + (0 if first else self.first_count)
        end = start + (self.first_count if first else self.second_count)
        dst = Int32(1 if self.first_gate == first else 3)
        lo, hi = Int32(start), Int32(end)
        if cute.arch.block_idx()[0] == 1:
            lo, hi, dst = Int32(0), Int32(self.tokens), Int32(0)
        bits = _block_max(p, lo, hi)
        if cute.arch.thread_idx()[0] == 0:
            f[dst] = cute.arch.fmax(
                bits.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            if dst == 0:
                f[2] = Float32(1 / 16)


@dataclass(frozen=True)
class BlockMaxOverlap(Overlap):
    """Publish current maxima while the first bank is packed.

    The first reduction clears just the two independent destinations.
    Each scan CTA supplies one maximum from 16 tokens or 16 chunks.
    The next launch consumes their maxima after every CTA has finished.
    """

    direct = True

    @cute.kernel
    def finish(self, p, f, first: cutlass.Constexpr):
        bits = _block_max(p, Int32(0), Int32(self.first_count))
        if cute.arch.thread_idx()[0] == 0:
            dst = 1 if self.first_gate else 3
            f[dst] = cute.arch.fmax(
                bits.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            f[4 - dst] = Float32(0)
            f[0] = Float32(0)
            f[2] = Float32(1 / 16)

    @cute.jit
    def publish(self, x, w, r, f, i, other: cutlass.Constexpr):
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        peak = Float32(0)
        dst = Int32(other)
        if i < self.tokens:
            dst = Int32(0)
            amax = self.peaks.peak(x, i, self.peaks.k)
            if lane == 0:
                peak = self.peaks.equalize(amax, i, r)
        else:
            peak = self.peaks.peak(
                w, self.second_count - 1 - (i - self.tokens), self.chunk
            )
        shared = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(16)
        )
        if lane == 0:
            shared[tid // 32] = peak.bitcast(Int32) & 0x7FFFFFFF
        cute.arch.sync_threads()
        bits = _warp_max(shared[lane % 16])
        if tid == 0:
            # Clamping and multiplication by a positive constant are
            # monotone. Positive FP32 factors sort in unsigned bit order.
            factor = cute.arch.fmax(
                bits.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            nvvm.inline_ptx_hl(
                "red.global.max.u32 [{$r0}], {$r1};",
                read_only_args=[f.iterator + dst, factor.bitcast(Int32)],
            )


@dataclass(frozen=True)
class ScatterOverlap(BlockMaxOverlap):
    """Mix the final weight tiles and balanced token scatter on one grid.

    The preceding launch publishes both maxima. Each CTA either packs
    one 64x64 weight tile or assigns 16 warps to 256-channel token slices.
    The branch is CTA-uniform, including the weight tile shared barrier.
    """

    joint = True
    scatter: WarpScatter

    @cute.kernel
    def pack_scatter(self, x, args, m: Int32):
        block = cute.arch.block_idx()[0]
        count = self.tokens * self.peaks.k // 4096
        total = self.second_count * self.chunk // 4096 + count
        a, b = self.partition(block, count, total)
        if a != b:
            buf = (args[3], args[2], *args[15:])
            self.scatter.scatter_warp(x, buf, m, a * 16 + cute.arch.warp_idx())
        elif cutlass.const_expr(self.first_gate):
            self.down.pack_block(args[1], args[10:15], block - a)
        else:
            self.gate.pack_block(args[0], args[5:10], block - a)


@dataclass(frozen=True)
class FixedSquareWeights(SquareWeights):
    """The FP32 factor is 2^-10. Only the local E4M3 codes are data dependent."""

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, True)
        c6 = self._e4m3_scale(peak * Float32(1024 / 6)).bitcast(Uint8)
        c4 = self._e4m3_scale(peak * Float32(256)).bitcast(Uint8)
        # E4M3 exponent bias 7, extra -10 for the common multiplier.
        f6 = (Int32(110 << 23) + (Int32(c6) << 20)).bitcast(Float32)
        f4 = (Int32(110 << 23) + (Int32(c4) << 20)).bitcast(Float32)
        e6, word = self._candidate(values, f6, True)
        e4, alt = self._candidate(values, f4, True)
        code = c6
        if e4 < e6:
            code, word = c4, alt
        return word, code


@dataclass(frozen=True)
class FixedBanks:
    """Pack two independent H128 banks alongside the dynamic input scan.

    CTA -> 64x64 weight tile -> warp 16x16 -> lane eight BF16 coefficients.
    SquareWeights owns both layouts and their common E4M3 block code.
    X CTA -> 16 warps -> one row and one partial per warp -> finish.
    All writes are disjoint. Only the final X reduction depends on this grid.
    """

    gate: FixedSquareWeights
    down: FixedSquareWeights
    peaks: Peaks
    tokens: int
    first: bool
    mixed: bool

    @property
    def n(self):
        # One 512-thread CTA owns 64x64 coefficients in both orientations.
        return self.peaks.o // 32

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        g, w, r, f, p = args[:5]
        if cutlass.const_expr(not self.mixed):
            self.peaks.rows(x, g, w, r, f, p, m).launch(
                grid=(self.tokens // 4, 1, 1), block=(128, 1, 1), stream=stream
            )
        self.pack(x, args).launch(
            grid=(self.n * 3 + (self.tokens // 16 if self.mixed else 0), 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )
        self.peaks.finish(p, f, m, f).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def pack(self, x, args):
        g, w, r, _f, p = args[:5]
        b = cute.arch.block_idx()[0]
        start = Int32(0)
        end = Int32(0)
        if cutlass.const_expr(self.mixed):
            total = self.n * 3 + self.tokens // 16
            count = self.tokens // 16
            if cutlass.const_expr(total * count >= 2**31):
                start = Int32(Int64(b) * count // total)
                end = Int32(Int64(b + 1) * count // total)
            else:
                start = b * count // total
                end = (b + 1) * count // total
        if start != end:
            self.peaks.input_row(
                x, start * 16 + cute.arch.warp_idx(), cute.arch.lane_idx(), r, p
            )
        else:
            block = b - start
            if cutlass.const_expr(not self.first):
                block = (block + 2 * self.n) % (3 * self.n)
            # The inherited tile routine takes a scale operand. FixedSquareWeights
            # ignores it. Pass a valid initialized view in each branch.
            if block < self.n * 2:
                self.gate.pack_block(g, (g, *args[6:10]), block)
            else:
                self.down.pack_block(w, (w, *args[11:15]), block - self.n * 2)


@dataclass(frozen=True)
class CompactScan(ScatterOverlap):
    """Current scales for short E32 pools with one partial per scan CTA.

    X, gate/up and down own consecutive ranges of partials. Each warp
    writes one peak into CTA scratch, then warp zero reduces the CTA.
    The next launch publishes three factors before any pack CTA reads
    them. All pack branches are CTA-uniform and write disjoint outputs.
    """

    width: int = 1024
    warps: int = 8

    @property
    def x_groups(self):
        return self.tokens // self.warps

    @property
    def groups(self):
        return self.peaks.o * 128 // (self.width * self.warps)

    @property
    def tiles(self):
        return self.peaks.o // 32

    def __post_init__(self):
        if (
            self.peaks.k,
            self.peaks.o,
            self.scatter.routes,
            self.first_gate,
            self.chunk,
        ) != (512, 16384, 4, True, 2048):
            raise ValueError("Expected E32 D512 top-four gate-first")
        if (
            self.tokens not in (4096, 8192)
            or self.warps not in (8, 16)
            or self.width not in (512, 1024, 2048)
        ):
            raise ValueError("Invalid scan geometry")
        if self.x_groups + 3 * self.groups > self.first_count:
            raise ValueError("Scan scratch too short")

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.scan_all(x, args).launch(
            grid=(self.x_groups + 3 * self.groups, 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )
        self.reduce_all(args[4], args[3]).launch(
            grid=(3, 1, 1), block=(256, 1, 1), stream=stream
        )
        self.prepare_all(x, args, m).launch(
            grid=(self.tokens * self.peaks.k // 4096 + 3 * self.tiles, 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def scan_all(self, x, args):
        g, w, r, _, p = args[:5]
        b = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        i = b * self.warps + warp
        peak = Float32(0)
        if b < self.x_groups:
            raw = self.peaks.peak(x, i, self.peaks.k)
            if lane == 0:
                peak = self.peaks.equalize(raw, i, r)
        elif b < self.x_groups + 2 * self.groups:
            peak = self.peaks.peak(g, i - self.tokens, self.width)
        else:
            peak = self.peaks.peak(
                w, i - self.tokens - 2 * self.groups * self.warps, self.width
            )
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(self.warps)
        )
        if lane == 0:
            scratch[warp] = peak.bitcast(Int32) & 0x7FFFFFFF
        cute.arch.sync_threads()
        if warp == 0:
            bits = _warp_max(scratch[lane % self.warps])
            if tid == 0:
                p[b] = bits.bitcast(Float32)

    @cute.jit
    def factor(self, bits):
        return cute.arch.fmax(
            bits.bitcast(Float32), Float32(1e-20), nan=True
        ) * Float32(1 / 1536)

    @cute.kernel
    def reduce_all(self, p, f):
        b = cute.arch.block_idx()[0]
        lo, hi, dst = Int32(0), Int32(self.x_groups), Int32(0)
        if b == 1:
            lo, hi, dst = (
                Int32(self.x_groups),
                Int32(self.x_groups + 2 * self.groups),
                Int32(1),
            )
        if b == 2:
            lo, hi, dst = (
                Int32(self.x_groups + 2 * self.groups),
                Int32(self.x_groups + 3 * self.groups),
                Int32(3),
            )
        bits = _block_max(p, lo, hi)
        if cute.arch.thread_idx()[0] == 0:
            f[dst] = self.factor(bits)
            if b == 0:
                f[2] = Float32(1 / 16)

    @cute.kernel
    def prepare_all(self, x, args, m: Int32):
        g, w, r, f = args[:4]
        b = cute.arch.block_idx()[0]
        count = self.tokens * self.peaks.k // 4096
        a, end = self.partition(b, count, count + 3 * self.tiles)
        block = b - a
        if a != end:
            self.scatter.scatter_warp(
                x, (f, r, *args[15:]), m, a * 16 + cute.arch.warp_idx()
            )
        elif block < 2 * self.tiles:
            self.gate.pack_block(g, args[5:10], block)
        else:
            self.down.pack_block(w, args[10:15], block - 2 * self.tiles)


@dataclass(frozen=True)
class GatePrefix(BlockMaxOverlap):
    """Publish all scales and pack only the gate bank before scatter."""

    @cute.jit
    def __call__(self, x, args, m, k, stream):
        self.scan(x, args[0], args[1], args[2], args[4]).launch(
            grid=(self.first_count // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(args[4], args[3], True).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream
        )
        self.overlap(x, args).launch(
            grid=(self.mixed + self.packs, 1, 1), block=(512, 1, 1), stream=stream
        )
