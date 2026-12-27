"""Fused delayed-scale NVFP4 publication for gate/up and down expert banks.

One 16-element fit for each orientation, with the transposed codes written
directly in the panel layout used by the adjoint. FP32 optimizer arithmetic.
"""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .expert_adamw import div, fma, read_f4, write_f4
from .expert_muon import stream_write_f4
from .expert_muon_apply import BF16Apply
from .mxfp8_saved import load_bf4
from .situ_eden_peaks import _block_max
from .situ_square_weights import StreamingSquareWeights


class Directional(StreamingSquareWeights):
    @cute.jit
    def swap(
        self,
        words,
        i: cutlass.Constexpr,
        j: cutlass.Constexpr,
        distance: cutlass.Constexpr,
        lane,
    ):
        high = (lane & distance) != 0
        send = words[i] if high else words[j]
        other = cute.arch.shuffle_sync_bfly(send, distance)
        if high:
            words[i] = other
        else:
            words[j] = other

    @cute.jit
    def fit(self, words, outer, distance: cutlass.Constexpr):
        v = cute.make_rmem_tensor(8, Float32)
        peak = Int32(0)
        for j in cutlass.range_constexpr(4):
            v[2 * j] = Float32(Uint16(words[j]).bitcast(BFloat16))
            v[2 * j + 1] = Float32(Uint16(words[j] >> 16).bitcast(BFloat16))
        for j in cutlass.range_constexpr(8):
            peak = cutlass.max(peak, v[j].bitcast(Int32) & 0x7FFFFFFF)
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, distance))
        s6 = self._e4m3_scale(peak.bitcast(Float32) / (Float32(6) * outer))
        s4 = self._e4m3_scale(peak.bitcast(Float32) / (Float32(4) * outer))
        a, word = self._local_candidate(v, s6.to(Float32) * outer)
        b, alt = self._local_candidate(v, s4.to(Float32) * outer)
        a += cute.arch.shuffle_sync_bfly(a, distance)
        b += cute.arch.shuffle_sync_bfly(b, distance)
        sf = s6.bitcast(Uint8)
        if b < a:
            word, sf = alt, s4.bitcast(Uint8)
        return Uint32(word), Uint32(sf)

    @cute.jit
    def pack_block(self, x, args, block):
        outer, forward, sf, backward, sb = args
        lane = cute.arch.lane_idx()
        tid = cute.arch.thread_idx()[0]
        wid = tid // 32
        k, m = self.width, self.rows
        rows = x.shape[0] // k
        r0 = block // (k // 64) * 64
        c0 = block % (k // 64) * 64
        row = r0 + wid // 4 * 16 + lane % 16
        col = c0 + wid % 4 * 16 + lane // 16 * 8
        bits = nvvm.inline_ptx_hl(
            "{.reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0; "
            "ld.global.L2::cache_hint.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}], policy;}",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + row * k + col],
        )
        words = cute.make_rmem_tensor(4, Uint32)
        for j in cutlass.range_constexpr(4):
            words[j] = bits[j]
        f, a = self.fit(words, outer[0], 16)
        # Transpose four 8x8 quadrants before quantization. Exchange one
        # coordinate bit at a time while preserving the BF16 storage bits.
        sel = Uint32(0x3276) if lane & 1 else Uint32(0x5410)
        for j in cutlass.range_constexpr(4):
            other = cute.arch.shuffle_sync_bfly(words[j], 1)
            words[j] = nvvm.inline_ptx_hl(
                "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
                write_only_types=[Uint32],
                read_only_args=[words[j], other, sel],
            )
        self.swap(words, 0, 1, 2, lane)
        self.swap(words, 2, 3, 2, lane)
        self.swap(words, 0, 2, 4, lane)
        self.swap(words, 1, 3, 4, lane)
        b, h = self.fit(words, outer[0], 8)
        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        alloc = cutlass.memory.SmemAllocator()
        space = alloc.allocate_tensor(Uint32, cute.make_layout((2, 16, 32), stride=(512, 32, 1)))
        sc = alloc.allocate_tensor(Uint32, cute.make_layout((2, 16, 16), stride=(256, 16, 1)))
        space[0, wid, lane ^ ((wid % 4) * 4)] = f
        space[1, wid, bw ^ ((wid // 4) * 4)] = b
        if lane < 16:
            sc[0, wid, lane] = a
        if bw < 16:
            sc[1, wid, bw] = h
        cute.arch.sync_threads()
        local = tid // 8
        chunk = tid % 8
        part = chunk // 2
        loc = (local % 16 + chunk % 2 * 16) ^ (part * 4)
        f = space[0, local // 16 * 4 + part, loc]
        b = space[1, part * 4 + local // 16, loc]
        dest = self.forward_row(r0 + local, rows) * k + c0 + chunk * 8
        dest2 = self.backward_row(r0, c0 + local, rows) * m + r0 % m + chunk * 8
        nvvm.inline_ptx_hl(self.forward_store, read_only_args=[forward.iterator + dest // 2, f])
        nvvm.inline_ptx_hl(self.backward_store, read_only_args=[backward.iterator + dest2 // 2, b])
        if tid < 64:
            a = Uint32(0)
            h = Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sc[0, tid // 16 * 4 + j, tid % 16] << (j * 8)
                h |= sc[1, j * 4 + tid // 16, tid % 16] << (j * 8)
            at = self.scale_offset(self.forward_row(r0 + tid, rows) * k + c0, k)
            of = self.backward_row(r0, c0 + tid, rows) * m + r0 % m
            st = of // 16
            if cutlass.const_expr(self.native):
                st = self.scale_offset(of, m)
            nvvm.inline_ptx_hl(self.forward_scale_store, read_only_args=[sf.iterator + at, a])
            nvvm.inline_ptx_hl(self.backward_scale_store, read_only_args=[sb.iterator + st, h])


@cute.jit
def update4(x, g, m, v, i, scalars):
    w = read_f4(x, i)
    grad = load_bf4(g, i)
    first, second = read_f4(m, i), read_f4(v, i)
    clip, decay, step, correction = scalars
    new = cute.make_rmem_tensor(4, Float32)
    mean = cute.make_rmem_tensor(4, Float32)
    sq = cute.make_rmem_tensor(4, Float32)
    for j in cutlass.range_constexpr(4):
        u = grad[j] * clip
        mean[j] = fma(Float32(0.9), first[j], fma(Float32(-0.9), u, u))
        sq[j] = fma(Float32(0.95), second[j], fma(Float32(-0.95), u * u, u * u))
        denom = div(cute.sqrt(sq[j]), correction) + Float32(1e-8)
        new[j] = fma(-decay, w[j], w[j]) - div(step * mean[j], denom)
    write_f4(x, i, new)
    write_f4(m, i, mean)
    write_f4(v, i, sq)
    words = cute.make_rmem_tensor(2, Uint32)
    for j in cutlass.range_constexpr(2):
        words[j] = nvvm.inline_ptx_hl(
            "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[Uint32],
            read_only_args=[new[2 * j + 1], new[2 * j]],
        )
    return words


@dataclass(frozen=True)
class AdamPack(Directional):
    staged: bool = False

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args).launch(grid=(n // 4096, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.jit
    def encode(self, words, outer):
        lane = cute.arch.lane_idx()
        f, a = self.fit(words, outer, 16)
        sel = Uint32(0x3276) if lane & 1 else Uint32(0x5410)
        for j in cutlass.range_constexpr(4):
            other = cute.arch.shuffle_sync_bfly(words[j], 1)
            words[j] = nvvm.inline_ptx_hl(
                "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
                write_only_types=[Uint32],
                read_only_args=[words[j], other, sel],
            )
        self.swap(words, 0, 1, 2, lane)
        self.swap(words, 2, 3, 2, lane)
        self.swap(words, 0, 2, 4, lane)
        self.swap(words, 1, 3, 4, lane)
        b, h = self.fit(words, outer, 8)
        return f, a, b, h

    @cute.kernel
    def kernel(self, x, args):
        grad, first, second, rates, outer, peaks, forward, sf, backward, sb = args
        lane = cute.arch.lane_idx()
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        wid = tid // 32
        k, m = self.width, self.rows
        rows = x.shape[0] // k
        r0 = block // (k // 64) * 64
        c0 = block % (k // 64) * 64
        row = wid // 4 * 16 + lane % 16
        col = wid % 4 * 16 + lane // 16 * 8
        scalars = read_f4(rates, 0)
        alloc = cutlass.memory.SmemAllocator()
        words = cute.make_rmem_tensor(4, Uint32)
        if cutlass.const_expr(self.staged):
            stage = alloc.allocate_tensor(Uint32, cute.make_layout(2048), byte_alignment=128)
            for j in cutlass.range_constexpr(2):
                u = tid // 16 + j * 32
                v = tid % 16 * 4
                w = update4(x, grad, first, second, (r0 + u) * k + c0 + v, scalars)
                for i in cutlass.range_constexpr(2):
                    stage[u * 32 + ((v // 2 + i) ^ ((u % 8) * 4))] = w[i]
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(4):
                words[i] = stage[row * 32 + ((col // 2 + i) ^ ((row % 8) * 4))]
        else:
            # Four neighboring lanes cover a contiguous 16-value row.
            # The two halves of the warp exchange 4-tuples within a row.
            for j in cutlass.range_constexpr(2):
                u = wid // 4 * 16 + lane // 4 + 8 * j
                v = wid % 4 * 16 + lane % 4 * 4
                w = update4(x, grad, first, second, (r0 + u) * k + c0 + v, scalars)
                for i in cutlass.range_constexpr(2):
                    words[j * 2 + i] = w[i]
            buf = cute.make_rmem_tensor(4, Uint32)
            # Target lane L needs source lanes 4*(L%8)+2*(L//16)+{0,1}
            # and the lower/upper 8 rows selected by bit 3 of L.
            for i in cutlass.range_constexpr(2):
                src = (lane % 8) * 4 + lane // 16 * 2 + i
                for j in cutlass.range_constexpr(2):
                    lo = cute.arch.shuffle_sync(words[j], src)
                    hi = cute.arch.shuffle_sync(words[j + 2], src)
                    buf[i * 2 + j] = hi if lane & 8 else lo
            for j in cutlass.range_constexpr(4):
                words[j] = buf[j]
        peak = Int32(0)
        for j in cutlass.range_constexpr(4):
            peak = cutlass.max(peak, Int32(words[j] & 0x7FFF))
            peak = cutlass.max(peak, Int32((words[j] >> 16) & 0x7FFF))
        peak = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
        if lane == 0:
            peaks[block * 16 + wid] = (peak << 16).bitcast(Float32)
        f, a, b, h = self.encode(words, outer[0])
        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        space = alloc.allocate_tensor(Uint32, cute.make_layout((2, 16, 32), stride=(512, 32, 1)))
        sc = alloc.allocate_tensor(Uint32, cute.make_layout((2, 16, 16), stride=(256, 16, 1)))
        space[0, wid, lane ^ ((wid % 4) * 4)] = f
        space[1, wid, bw ^ ((wid // 4) * 4)] = b
        if lane < 16:
            sc[0, wid, lane] = a
        if bw < 16:
            sc[1, wid, bw] = h
        cute.arch.sync_threads()
        local = tid // 8
        chunk = tid % 8
        part = chunk // 2
        loc = (local % 16 + chunk % 2 * 16) ^ (part * 4)
        f = space[0, local // 16 * 4 + part, loc]
        b = space[1, part * 4 + local // 16, loc]
        dest = self.forward_row(r0 + local, rows) * k + c0 + chunk * 8
        dest2 = self.backward_row(r0, c0 + local, rows) * m + r0 % m + chunk * 8
        nvvm.inline_ptx_hl(self.forward_store, read_only_args=[forward.iterator + dest // 2, f])
        nvvm.inline_ptx_hl(self.backward_store, read_only_args=[backward.iterator + dest2 // 2, b])
        if tid < 64:
            a = Uint32(0)
            h = Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sc[0, tid // 16 * 4 + j, tid % 16] << (j * 8)
                h |= sc[1, j * 4 + tid // 16, tid % 16] << (j * 8)
            at = self.scale_offset(self.forward_row(r0 + tid, rows) * k + c0, k)
            of = self.backward_row(r0, c0 + tid, rows) * m + r0 % m
            st = of // 16
            if cutlass.const_expr(self.native):
                st = self.scale_offset(of, m)
            nvvm.inline_ptx_hl(self.forward_scale_store, read_only_args=[sf.iterator + at, a])
            nvvm.inline_ptx_hl(self.backward_scale_store, read_only_args=[sb.iterator + st, h])


class ReadPending(AdamPack):
    @cute.jit
    def encode(self, words, outer):
        return AdamPack.encode(self, words, outer * Float32(1 / 768))


@dataclass(frozen=True)
class MuonPack(BF16Apply):
    codec: AdamPack | None = None
    fit_unroll: int = 1
    split_hidden: bool = False

    @property
    def split_down(self):
        return self.down and self.split_hidden

    def __post_init__(self):
        super().__post_init__()
        if (
            (self.columns, self.publish_unroll) != (2, 8)
            or self.codec is None
            or self.fit_unroll not in (1, 2, 4)
        ):
            raise ValueError("Expected 64x128 publication")
        if self.split_hidden and (self.hidden, self.width) != (128, 1024):
            raise ValueError("Split publication requires H128 blocks of an H256 D1024 bank")
        physical = self.hidden * (2 if self.split_hidden else 1)
        if self.codec.gate == self.down or (self.codec.rows, self.codec.width) != (
            (self.width, physical) if self.down else (2 * physical, self.width)
        ):
            raise ValueError("Inconsistent Muon bank")

    @cute.jit
    def publish(
        self,
        prefetched,
        sm,
        b,
        r,
        c,
        nc: cutlass.Constexpr,
        master,
        packed,
        peaks,
        rates,
    ):
        tid = cute.arch.thread_idx()[0]
        warp, lane = tid // 32, tid % 32
        k, m = self.codec.width, self.codec.rows
        n = master.shape[0]
        rows = n // k
        r0 = b * (self.hidden * self.width // k) + r * 64
        c0 = c * 64
        if cutlass.const_expr(self.split_down):
            r0 = b // 2 * self.width + r * 64
            c0 = b % 2 * 128
        # The last peak slot is read-only through this grid. Finalize replaces
        # it after every CTA has packed against the same preceding maximum.
        outer = peaks[n // 1024] * Float32(1 / 768)
        high = Int32(0)
        decay, step = rates[0], rates[1]
        # Rounded direction -> rounded weight. Each lane owns both words it
        # overwrites. No other thread reads them before the barrier below.
        for t in cutlass.range_constexpr(8):
            u = t * 8 + warp
            off = u * 64 + ((lane * 2) ^ ((u % 8) * 4))
            values = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(2):
                word = sm[off + j]
                dir0 = Float32(Uint16(word).bitcast(BFloat16))
                dir1 = Float32(Uint16(word >> 16).bitcast(BFloat16))
                lo = fma(step, dir0, prefetched[t, 2 * j] * decay)
                hi = fma(step, dir1, prefetched[t, 2 * j + 1] * decay)
                high = cutlass.max(high, lo.bitcast(Int32) & 0x7FFFFFFF)
                high = cutlass.max(high, hi.bitcast(Int32) & 0x7FFFFFFF)
                values[2 * j], values[2 * j + 1] = lo, hi
                sm[off + j] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Uint32],
                    read_only_args=[hi, lo],
                )
            stream_write_f4(master, (r0 + u) * k + c0 + lane * 4, values)
        high = nvvm.redux_sync(high, nvvm.ReductionKind.MAX, Int32(-1))
        if lane == 0:
            tile = cute.arch.block_idx()[0]
            peaks[b * (self.hidden * self.width // 1024) + tile * 8 + warp] = Float32(
                BFloat16(high.bitcast(Float32))
            )
        cute.arch.sync_threads()

        # Word ranges in the retired three-stage GEMM allocation:
        # 0:4096 BF16 pairs, 4096:6144 payloads, 6144:7168 scale codes.
        bw = lane % 8 + lane // 16 * 8 + lane // 8 % 2 * 16
        for part in cutlass.range(4, unroll=self.fit_unroll):
            row = part * 16 + lane % 16
            col = warp * 8 + lane // 16 * 4
            words = cute.make_rmem_tensor(4, Uint32)
            for j in cutlass.range_constexpr(4):
                words[j] = sm[row * 64 + ((col + j) ^ ((row % 8) * 4))]
            f, a, d, h = self.codec.encode(words, outer)
            fi = part * 8 + warp
            bi = warp * 4 + part
            sm[4096 + fi * 32 + (lane ^ ((warp % 4) * 4))] = f
            sm[5120 + bi * 32 + (bw ^ (part * 4))] = d
            if lane < 16:
                sm[6144 + fi * 16 + lane] = a
            if bw < 16:
                sm[6656 + bi * 16 + bw] = h
        cute.arch.sync_threads()
        # Four contiguous eight-value chunks per direction per thread.
        for j in cutlass.range_constexpr(4):
            row = tid // 16 + j * 16
            chunk = tid % 16
            part = chunk // 2
            loc = (row % 16 + chunk % 2 * 16) ^ ((part % 4) * 4)
            f = sm[4096 + (row // 16 * 8 + part) * 32 + loc]
            at = self.codec.forward_row(r0 + row, rows) * k + c0 + chunk * 8
            nvvm.inline_ptx_hl(self.codec.forward_store, read_only_args=[packed.iterator + at // 2, f])
            row = tid // 8 + j * 32
            chunk = tid % 8
            part = chunk // 2
            loc = (row % 16 + chunk % 2 * 16) ^ (part * 4)
            d = sm[5120 + (row // 16 * 4 + part) * 32 + loc]
            at = self.codec.backward_row(r0, c0 + row, rows) * m + r0 % m + chunk * 8
            nvvm.inline_ptx_hl(
                self.codec.backward_store,
                read_only_args=[packed.iterator + n // 2 + at // 2, d],
            )
        if tid < 128:
            row = tid % 64
            half = tid // 64
            a, h = Uint32(0), Uint32(0)
            for j in cutlass.range_constexpr(4):
                a |= sm[6144 + (row // 16 * 8 + half * 4 + j) * 16 + row % 16] << (j * 8)
                h |= sm[6656 + (tid // 16 * 4 + j) * 16 + tid % 16] << (j * 8)
            at = self.codec.forward_row(r0 + row, rows) * k + c0 + half * 64
            bt = self.codec.backward_row(r0, c0 + tid, rows) * m + r0 % m
            nvvm.inline_ptx_hl(
                self.codec.forward_scale_store,
                read_only_args=[
                    packed.iterator + n + self.codec.scale_offset(at, k),
                    a,
                ],
            )
            nvvm.inline_ptx_hl(
                self.codec.backward_scale_store,
                read_only_args=[
                    packed.iterator + n + n // 16 + self.codec.scale_offset(bt, m),
                    h,
                ],
            )


@dataclass(frozen=True)
class Publication:
    """Each block occupies [2N summaries, previous, pad3, N summaries, previous, pad3]."""

    down: int
    chunk: int = 0

    def __post_init__(self):
        if (
            self.down < 4
            or self.down % 4
            or self.chunk < 0
            or self.chunk
            and (self.chunk % 4 or self.down % (4 * self.chunk))
        ):
            raise ValueError("Expected full aligned scale reductions")

    @cute.jit
    def __call__(self, x, args, banks: Int32, width: Int32, stream):
        scratch, outer, flags = args
        if cutlass.const_expr(self.chunk != 0):
            self.reduce(x, scratch).launch(
                grid=(banks // 2 * (3 * self.down // self.chunk), 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )
        self.finish(x, scratch, outer, flags).launch(
            grid=(banks, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def reduce(self, x, scratch):
        block = cute.arch.block_idx()[0]
        # Skip the two history words and their padding without reading them.
        flat = block * self.chunk
        offset = flat + 8 * (flat // (3 * self.down)) + 4 * ((flat % (3 * self.down)) // (2 * self.down))
        top = _block_max(x, offset, offset + self.chunk)
        if cute.arch.thread_idx()[0] == 0:
            scratch[block] = top.bitcast(Float32)

    @cute.kernel
    def finish(self, x, scratch, outer, flags):
        bank = cute.arch.block_idx()[0]
        flat = (bank // 2) * 3 * self.down + (bank % 2) * 2 * self.down
        n = (2 - bank % 2) * self.down
        lo = flat + bank * 4
        if cutlass.const_expr(self.chunk != 0):
            top = _block_max(scratch, flat // self.chunk, (flat + n) // self.chunk)
        else:
            top = _block_max(x, lo, lo + n)
        if cute.arch.thread_idx()[0] == 0:
            factor = x[lo + n] * Float32(1 / 768)
            value = top.bitcast(Float32)
            outer[bank] = factor
            x[lo + n] = cute.arch.fmax(value, Float32(1e-20), nan=True)
            if not (value <= factor * Float32(1792)):
                flags[4 * bank] = Int32(1)
