"""Scatter hidden-route dY before the tensor-wide scale reduction."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int16, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mxfp8_saved import load_bf4
from .situ_eden import Codec, vector_load_ptx


@dataclass(frozen=True)
class ScatterRow(Codec):
    """Pack each token once. Keep only the unrounded scale in token order."""

    width: int
    routes: int
    cast: bool
    threads: int = 128
    stream_reads: bool = False
    rotation_size = 0

    def __post_init__(self):
        if (
            self.width <= 0
            or self.width % 128
            or not 1 <= self.routes <= 8
            or self.threads != 128
        ):
            raise ValueError("Invalid gradient scatter layout")

    @cute.jit
    def __call__(self, g, args, m: Int32, d: Int32, stream):
        self.kernel(g, args).launch(
            grid=(m * self.width // (4 * self.threads), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, g, args):
        inverse, q, tmp = args[:3]
        start = (
            cute.arch.block_idx()[0] * self.threads + cute.arch.thread_idx()[0]
        ) * 4
        values = cute.make_rmem_tensor(4, Float32)
        if cutlass.const_expr(self.cast):
            loaded = nvvm.inline_ptx_hl(
                vector_load_ptx(4, "f32", self.stream_reads),
                write_only_types=[Float32] * 4,
                read_only_args=[g.iterator + start],
            )
            words = cute.make_rmem_tensor(2, Uint32)
            for i in cutlass.range_constexpr(2):
                words[i] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                    write_only_types=[Uint32],
                    read_only_args=[loaded[2 * i], loaded[2 * i + 1]],
                )
                values[2 * i] = Float32(Uint16(words[i]).bitcast(BFloat16))
                values[2 * i + 1] = Float32(Uint16(words[i] >> 16).bitcast(BFloat16))
            if cutlass.const_expr(len(args) > 3):
                nvvm.inline_ptx_hl(
                    "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
                    read_only_args=[args[3].iterator + start, words[0], words[1]],
                )
        else:
            loaded = load_bf4(g, start)
            for i in cutlass.range_constexpr(4):
                values[i] = loaded[i]
        self.eden(values, inverse, (q, inverse), tmp, start, False)

    @cute.jit
    def store4(self, targets, start, word):
        q, inverse = targets
        row, col = start // self.width, start % self.width
        lane = cute.arch.lane_idx()
        slot = Int32(-1)
        if lane < self.routes:
            raw = inverse[row * self.routes + lane]
            if (raw >= 0) & (raw < inverse.shape[0]):
                slot = Int32(raw)
        for j in cutlass.range_constexpr(self.routes):
            dst = cute.arch.shuffle_sync(slot, j)
            if dst >= 0:
                nvvm.inline_ptx_hl(
                    "st.global.u16 [{$r0}], {$r1};",
                    read_only_args=[
                        q.iterator + (dst * self.width + col) // 2,
                        Int16(word),
                    ],
                )
