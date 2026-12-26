"""Schedule probes for exact 64-slot partner tiles."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
from cutlass import Float8E4M3FN, Float32, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels import situ_partner_tile


@dataclass(frozen=True)
class Stores(situ_partner_tile.PartnerTile):
    compact: bool = False
    early: bool = False
    wide: bool = True

    @cute.jit
    def encode(self, vals, outer, q, start):
        p = self.partner
        peak = Int32(0)
        for j in cutlass.range_constexpr(16):
            peak = cutlass.max(peak, vals[j].bitcast(Int32) & 0x7FFFFFFF)
        s6 = p._e4m3_scale(peak.bitcast(Float32) / (Float32(6) * outer))
        s4 = p._e4m3_scale(peak.bitcast(Float32) / (Float32(4) * outer))
        e6, w6 = p.wide_candidate(vals, s6.to(Float32) * outer)
        e4, w4 = p.wide_candidate(vals, s4.to(Float32) * outer)
        code = s6.bitcast(Uint8)
        a, b = w6[0], w6[1]
        if e4 < e6:
            code = s4.bitcast(Uint8)
            a, b = w4[0], w4[1]
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + start // 2, a, b],
        )
        return code

    @cute.jit
    def transpose(self, x, args, m, k, block):
        p = self.partner
        scales, outer, signs, q, s = args[:5]
        if cutlass.const_expr(p.static_width > 0):
            k = Int32(p.static_width)
        if cutlass.const_expr(p.reverse):
            block = m // 64 * (k // self.cols) - 1 - block
        row0 = block // (k // self.cols) * 64
        col0 = block % (k // self.cols) * self.cols
        if cutlass.const_expr(self.early):
            row0 = block // (k // self.cols * 2) * 128 + block % 2 * 64
            col0 = block // 2 % (k // self.cols) * self.cols
        tid = cute.arch.thread_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(64 * self.cols)
        )
        for step in cutlass.range_constexpr(4 * self.cols // self.threads):
            pos = tid + step * self.threads
            row = pos // (self.cols // 16)
            col = (pos % (self.cols // 16)) * 16
            index = (row0 + row) * k + col0 + col
            factor = scales[p.scale_offset(index, k)].bitcast(Float8E4M3FN).to(Float32)
            if cutlass.const_expr(p.weight_z):
                factor *= Float32(0.0625) * args[10][row0 + row]
            else:
                factor *= outer[0]
            if signs[(row0 + row) % 128] < Float32(0.5):
                factor = -factor
            words = nvvm.inline_ptx_hl(
                "ld.global.v2.u32 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[Uint32, Uint32],
                read_only_args=[x.iterator + index // 2],
            )
            # Distribute rows across banks at the write, then spread
            # four independent 16-row groups over banks at the read.
            mask = (row % (512 // self.cols)) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
            for j in cutlass.range_constexpr(8):
                a, b = p._decode_native_pair(Int32(words[j // 4] >> (8 * (j % 4))))
                scratch[row * self.cols + ((col + 2 * j) ^ mask)] = a * factor
                scratch[row * self.cols + ((col + 2 * j + 1) ^ mask)] = b * factor
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(4 * self.cols // self.threads):
            pos = tid + step * self.threads
            col = pos // 4
            row = (pos % 4) * 16
            vals = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                mask = (
                    ((row + j) % (512 // self.cols))
                    ^ ((col // 32) * 8)
                    ^ ((row // 16) * 8)
                )
                vals[j] = scratch[(row + j) * self.cols + (col ^ mask)]
            p.wide_rotate(vals, signs, presigned=True)
            capacity = p.segment
            dest = (
                ((row0 // capacity) * k + col0 + col) * capacity + row0 % capacity + row
            )
            if cutlass.const_expr(self.wide):
                scale = self.encode(vals, outer[0] * Float32(32), q, dest)
            else:
                scale = p.wide_fit(vals, outer[0] * Float32(32), q, dest)
            if cutlass.const_expr(self.compact):
                word = Uint32(scale)
                word |= cute.arch.shuffle_sync_bfly(word, 1) << 8
                word |= cute.arch.shuffle_sync_bfly(word, 2) << 16
                address = p.scale_offset(dest, capacity)
                if pos % 4 == 0:
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[
                            s.iterator + address,
                            word,
                        ],
                    )
            else:
                s[p.scale_offset(dest, capacity)] = scale


@contextmanager
def variant(key):
    if key == "base":
        yield
        return

    def select(*args):
        return Stores(*args, compact="s" in key, early="p" in key, wide="v" in key)

    with patch.object(situ_partner_tile, "PartnerTile", select):
        yield
