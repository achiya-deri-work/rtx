"""Single-pass /6 versus 4/6, with shared RHT128 along the GEMM reduction axis."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import _alloc, _check_buffers
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_direct import SaveBoth
from rtx.kernels.mxfp8_saved import launch


@dataclass(frozen=True)
class Operand(SaveBoth):
    width: int
    weight: bool
    rotated: bool
    both: bool
    rotation_size = 128
    vpl = 16
    ptx_pairs = False

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m * (self.width // 16) // 128, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        signs, q, s = args
        outer = (
            Float32(1 / 1024) if cutlass.const_expr(self.weight) else Float32(1 / 128)
        )
        idx = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        start = idx * 16
        t = cute.make_rmem_tensor(16, Float32)
        raw = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + start],
        )
        for j in cutlass.range_constexpr(8):
            t[2 * j] = Uint16(raw[j]).bitcast(BFloat16).to(Float32)
            t[2 * j + 1] = Uint16(raw[j] >> 16).bitcast(BFloat16).to(Float32)
        if cutlass.const_expr(self.rotated):
            mask = signs[idx % (self.width // 16)]
            for j in cutlass.range_constexpr(16):
                t[j] = (t[j].bitcast(Int32) ^ (((mask >> j) & 1) << 31)).bitcast(
                    Float32
                )
            self.wide_rotate(t, signs, True)
        if cutlass.const_expr(self.both):
            self.encode(t, q, s, start, self.width, outer)
        else:
            peak = Int32(0)
            for j in cutlass.range_constexpr(16):
                peak = cutlass.max(peak, t[j].bitcast(Int32) & 0x7FFFFFFF)
            scale = self._e4m3_scale(peak.bitcast(Float32) / outer / Float32(6))
            _, words = self.wide_candidate(t, scale.to(Float32) * outer)
            nvvm.inline_ptx_hl(
                "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[q.iterator + start // 2, words[0], words[1]],
            )
            s[self.scale_offset(start, self.width)] = scale.bitcast(Uint8)


def pack(x, signs, weight, rotate, both):
    _check_sm12x(x.device)
    m, k = x.shape
    if k not in (768, 1024) or m <= 0 or m % 128 or m * k >= 2**31:
        raise ValueError("Expected complete tiles at D768 or D1024")
    _check_buffers(
        x.device, [x, signs], [((m, k), torch.bfloat16), ((k // 16,), torch.int32)]
    )
    if x.data_ptr() % 32:
        x = x.clone()
    q, s = _alloc(x, m, k)
    launch(Operand(k, weight, rotate, both), m, k, x, signs, q, s)
    return q, s
