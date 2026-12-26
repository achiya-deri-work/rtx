"""Distribute scale and metadata stores over the warp for balanced SiTU."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_scatter import Scatter


@dataclass(frozen=True)
class WarpScatter(Scatter):
    """Share route loads and stores across the warp. Each lane owns one rank."""

    warps: int = 4
    grouped: bool = True

    def __post_init__(self):
        if self.width <= 0 or self.width % 256 or not 1 <= self.routes <= 8:
            raise ValueError(
                "Warp scatter requires a 256-aligned width and one to eight routes"
            )
        if self.warps not in (2, 4, 8):
            raise ValueError("Expected two, four or eight warps per CTA")

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.scatter(x, args, m).launch(
            grid=(m * self.width // (256 * self.warps), 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def scatter(self, x, args, m: Int32):
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        self.scatter_warp(x, args, m, warp)

    @cute.jit
    def equalized(self, words, eq):
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32) / eq
            values[2 * j + 1] = (
                Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32) / eq
            )
        return values

    @cute.jit
    def scatter_warp(self, x, args, m: Int32, warp):
        outer, equalizer, inverse, q, s, r, index = args[:7]
        lane = cute.arch.lane_idx()
        d = self.width
        row = warp // (d // 256)
        start = warp % (d // 256) * 256
        col = start + lane % 16 * 16 + lane // 16 * 8
        local = Int32(-1)
        if lane < self.routes:
            raw = inverse[row * self.routes + lane]
            if (raw >= 0) & (raw < m * self.routes):
                local = Int32(raw)
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + row * d + col],
        )
        eq = equalizer[row]
        if (start == 0) & (local >= 0):
            r[local] = eq
            index[local] = row
        values = self.equalized(words, eq)
        word, scale = self.encode46(values, outer[0], False)
        payload = cute.arch.shuffle_sync(word, lane // 2 + lane % 2 * 16)
        codes = Uint32(scale)
        codes |= cute.arch.shuffle_sync_bfly(codes, 1) << 8
        codes |= cute.arch.shuffle_sync_bfly(codes, 2) << 16
        # An optional extra destination keeps the original token order.
        # Shared SiTU uses exactly these codes and native MMA scale tiles.
        if cutlass.const_expr(len(args) == 9):
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[
                    args[7].iterator + (row * d + start) // 2 + lane * 4,
                    payload,
                ],
            )
            if (lane < 16) & (lane % 4 == 0):
                pos = self.scale_offset(row * d + col, d)
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[args[8].iterator + pos, codes],
                )
        # One 32-bit scale store per 64 channels and destination.
        # All four words for each of up to eight destinations fit in a warp.
        if cutlass.const_expr(self.grouped):
            dest = cute.arch.shuffle_sync(local, lane // 4)
            data = cute.arch.shuffle_sync(codes, lane % 4 * 4)
            if dest >= 0:
                pos = self.scale_offset(dest * d + start + lane % 4 * 64, d)
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[s.iterator + pos, data],
                )
        for rank in cutlass.range_constexpr(self.routes):
            slot = cute.arch.shuffle_sync(local, rank)
            if slot >= 0:
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[
                        q.iterator + (slot * d + start) // 2 + lane * 4,
                        payload,
                    ],
                )
                if cutlass.const_expr(not self.grouped):  # noqa: SIM102
                    if (lane < 16) & (lane % 4 == 0):
                        pos = self.scale_offset(slot * d + col, d)
                        nvvm.inline_ptx_hl(
                            "st.global.u32 [{$r0}], {$r1};",
                            read_only_args=[s.iterator + pos, codes],
                        )
