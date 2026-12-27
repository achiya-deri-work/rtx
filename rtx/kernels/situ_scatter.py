"""Pack balanced SiTU tokens once and write directly into all expert slots."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import Codec


@dataclass(frozen=True)
class Scatter(Codec):
    width: int
    routes: int
    save_tokens: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.kernel(x, args, m).launch(
            grid=(m * self.width // 1024, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        outer, equalizer, inverse, q, s, r, index = args[:7]
        lane = cute.arch.lane_idx()
        warp = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        d = self.width
        row = warp // (d // 256)
        start = warp % (d // 256) * 256
        col = start + lane % 16 * 16 + lane // 16 * 8
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + row * d + col],
        )
        values = cute.make_rmem_tensor(8, Float32)
        eq = equalizer[row]
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32) / eq
            values[2 * j + 1] = (
                Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32) / eq
            )
        word, scale = self.encode46(values, outer[0], False)
        # Permute to a single contiguous 128-byte store per route.
        src = lane // 2 + lane % 2 * 16
        payload = cute.arch.shuffle_sync(word, src)
        codes = Uint32(scale)
        codes |= cute.arch.shuffle_sync_bfly(codes, 1) << 8
        codes |= cute.arch.shuffle_sync_bfly(codes, 2) << 16
        if cutlass.const_expr(self.save_tokens):
            # The same bits feed every route. Save a single token-order copy
            # while both payload and swizzled scale codes are in registers.
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[args[7].iterator + (row * d + start) // 2 + lane * 4, payload],
            )
            if (lane < 16) & (lane % 4 == 0):
                pos = self.scale_offset(row * d + col, d)
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[args[8].iterator + pos, codes],
                )
        for rank in cutlass.range_constexpr(self.routes):
            raw = inverse[row * self.routes + rank]
            if (raw >= 0) & (raw < m * self.routes):
                slot = Int32(raw)
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[
                        q.iterator + (slot * d + start) // 2 + lane * 4,
                        payload,
                    ],
                )
                if (lane < 16) & (lane % 4 == 0):
                    pos = self.scale_offset(slot * d + col, d)
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[s.iterator + pos, codes],
                    )
                if (start == 0) & (lane == 0):
                    r[slot] = eq
                    index[slot] = row
