"""Unrotated row gradients for square-weight SiTU, with a BF16 copy for dW."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.situ_eden import Codec


@dataclass(frozen=True)
class WideCastRow(Codec):
    """Pack independent row groups while preserving the four-value SSE subtrees."""

    vpl: int = 16
    refine: bool = True
    threads: int = 128
    wide: bool = False

    def __post_init__(self):
        if (
            self.vpl not in (8, 16)
            or self.threads not in (64, 128, 256)
            or (self.refine and self.vpl != 16)
        ):
            raise ValueError("Invalid row pack geometry")

    @cute.jit
    def __call__(self, g, args, m: Int32, k: Int32, stream):
        self.kernel(g, args).launch(
            grid=(m * k // (self.vpl * self.threads), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, g, args):
        signs, copy, q, tmp = args
        start = (
            cute.arch.block_idx()[0] * self.threads + cute.arch.thread_idx()[0]
        ) * self.vpl
        values = cute.make_rmem_tensor(self.vpl, Float32)
        for j in cutlass.range_constexpr(self.vpl // 8):
            offset = start + j * 8
            if cutlass.const_expr(self.wide):
                words = nvvm.inline_ptx_hl(
                    "ld.global.v8.f32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                    write_only_types=[Float32] * 8,
                    read_only_args=[g.iterator + offset],
                )
            else:
                first = nvvm.inline_ptx_hl(
                    "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Float32] * 4,
                    read_only_args=[g.iterator + offset],
                )
                second = nvvm.inline_ptx_hl(
                    "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Float32] * 4,
                    read_only_args=[g.iterator + offset + 4],
                )
                words = (*first, *second)
            packed = cute.make_rmem_tensor(4, Uint32)
            for i in cutlass.range_constexpr(4):
                packed[i] = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                    write_only_types=[Uint32],
                    read_only_args=[words[2 * i], words[2 * i + 1]],
                )
                values[8 * j + 2 * i] = Float32(Uint16(packed[i]).bitcast(BFloat16))
                values[8 * j + 2 * i + 1] = Float32(
                    Uint16(packed[i] >> 16).bitcast(BFloat16)
                )
            nvvm.inline_ptx_hl(
                "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[
                    copy.iterator + offset,
                    packed[0],
                    packed[1],
                    packed[2],
                    packed[3],
                ],
            )
        self.wide_eden(values, signs, q, tmp, start, rotate=False)
