"""Gather packed FP4 blocks from token order into expert TMA scale tiles."""

from dataclasses import dataclass

import cutlass
from cutlass import Int32, Uint8, Uint64, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm


@dataclass(frozen=True)
class Gather:
    tokens: int
    slots: int
    experts: int
    routes: int
    equalize: bool = False
    native_input: bool = False

    @cute.jit
    def scale_index(self, row, col, width):
        tile = (row // 128 * (width // 8) + col // 8) * 1024
        return (
            tile + (row % 32) * 16 + (row // 32 % 4) * 4 + col % 4 + col // 4 % 2 * 512
        )

    @cute.jit
    def __call__(self, x, args, m: Int32, d: Int32, stream):
        self.kernel((x, *args), m, d).launch(
            grid=(cute.ceil_div(m * self.experts, 8), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, args, m: Int32, d: Int32):
        x, s, ids, inverse, q, scales = args[:6]
        row = cute.arch.block_idx()[0] * 8 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        token = Int32(-1)
        if row < m * self.experts and row % m < self.slots:
            slot = row // m * self.slots + row % m
            candidate = Int32(ids[slot])
            if candidate >= 0 and candidate < self.tokens:
                for rank in cutlass.range_constexpr(self.routes):
                    if inverse[candidate * self.routes + rank] == slot:
                        token = candidate
        if cutlass.const_expr(self.equalize):  # noqa: SIM102 - compile-time buffer contract
            if lane == 0:
                value = cutlass.Float32(1)
                if token >= 0:
                    value = args[6][token]
                args[7][row] = value
                if cutlass.const_expr(len(args) > 8):
                    args[8][row] = token
        width = d // 16
        for col in cutlass.range(lane, width, 32, unroll=1):
            bits = Uint64(0)
            scale = Uint8(0)
            if token >= 0:
                src = token * width + col
                bits = nvvm.inline_ptx_hl(
                    "ld.global.u64 {$w0}, [{$r0}];",
                    write_only_types=[Uint64],
                    read_only_args=[x.iterator + src * 8],
                )
                if cutlass.const_expr(self.native_input):
                    scale = s[self.scale_index(token, col, width)]
                else:
                    scale = s[src]
            dst = row * width + col
            nvvm.inline_ptx_hl(
                "st.global.u64 [{$r0}], {$r1};",
                read_only_args=[q.iterator + dst * 8, bits],
            )
            scales[self.scale_index(row, col, width)] = scale
