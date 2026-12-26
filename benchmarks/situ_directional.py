"""One BF16 load for independent forward and adjoint NVFP4 expert weights."""

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.situ_square_weights import StreamingSquareWeights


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
        space = alloc.allocate_tensor(
            Uint32, cute.make_layout((2, 16, 32), stride=(512, 32, 1))
        )
        sc = alloc.allocate_tensor(
            Uint32, cute.make_layout((2, 16, 16), stride=(256, 16, 1))
        )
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
        nvvm.inline_ptx_hl(
            self.forward_store, read_only_args=[forward.iterator + dest // 2, f]
        )
        nvvm.inline_ptx_hl(
            self.backward_store, read_only_args=[backward.iterator + dest2 // 2, b]
        )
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
            nvvm.inline_ptx_hl(
                self.forward_scale_store, read_only_args=[sf.iterator + at, a]
            )
            nvvm.inline_ptx_hl(
                self.backward_scale_store, read_only_args=[sb.iterator + st, h]
            )
