"""Direct warp-vector stores for the one-wave 4K D512 output projection.

The packer reads W rows in the order that makes each MMA lane own a
contiguous BF16 output vector. The epilogue reverses this transformation in
the store address. No extra weight allocation or matrix transpose is needed.
"""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .eden_projection import HandoffPack


@cute.jit
def permute(row, vec: cutlass.Constexpr):
    if cutlass.const_expr(vec == 4):
        row = (
            row // 32 * 32
            + row // 16 % 2 * 16
            + row % 8 // 2 * 4
            + row // 8 % 2 * 2
            + row % 2
        )
    if cutlass.const_expr(vec == 8):
        row = (
            row // 64 * 64
            + row // 16 % 2 * 32
            + row % 8 // 2 * 8
            + row // 32 % 2 * 4
            + row // 8 % 2 * 2
            + row % 2
        )
    if cutlass.const_expr(vec == 16):
        row = (
            row // 128 * 128
            + row // 16 % 2 * 64
            + row % 8 // 2 * 16
            + row // 32 % 4 * 4
            + row // 8 % 2 * 2
            + row % 2
        )
    return row


@dataclass(frozen=True)
class Packed(HandoffPack):
    vec: int
    warps: int = 8
    trigger: bool = True

    @property
    def pack_warps(self):
        return self.warps

    @cute.jit
    def pack(self, src, q, s, warp, outer):
        lane = cute.arch.lane_idx()
        k = self.width
        tile = warp // 64
        row = tile // (k // 128) * 128 + warp // 2 % 32 + lane % 16 // 4 * 32
        col = tile % (k // 128) * 128 + warp % 2 * 64 + lane % 4 * 16 + lane // 16 * 8
        physical = row
        if outer == Float32(1 / 1024):
            physical = permute(row, self.vec)
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[src.iterator + physical * k + col],
        )
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            values[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
        word, scale = self.encode46(values, outer, False)
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (row * k + col) // 2, word],
        )
        if lane < 16:
            s[tile * 1024 + warp % 2 * 512 + warp // 2 % 32 * 16 + lane] = scale


class VectorStore:
    # Reuse the custom register epilogue hook. All N output columns are written.
    glu = True
    glu_scratch_elems = 4

    def _setup_groups(self):
        pass

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        scale = Float32(1 / 131072)
        for j in cutlass.range_constexpr(64 // self.vec):
            pos = j % 4 * 2 + j // 4 * 4 * self.vec
            row = tile[0] * 128 + coords[pos][0]
            col = tile[1] * 128 + permute(coords[pos][1], self.vec)
            words = cute.make_rmem_tensor(self.vec // 2, Uint32)
            for i in cutlass.range_constexpr(self.vec // 2):
                p = pos + i * 8
                words[i] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                    write_only_types=[Uint32],
                    read_only_args=[acc[p] * scale, acc[p + 1] * scale],
                )
            nvvm.inline_ptx_hl(
                self.store,
                read_only_args=[out.iterator + row * self.n + col]
                + [words[i] for i in range(self.vec // 2)],
            )


def set_vector(op, vec):
    op.vec = vec
    regs = ", ".join(f"{{$r{i + 1}}}" for i in range(vec // 2))
    typ = "u32" if vec == 2 else f"v{vec // 2}.u32"
    op.store = (
        "st.global."
        + typ
        + " [{$r0}], "
        + (regs if vec == 2 else "{ " + regs + " }")
        + ";"
    )
