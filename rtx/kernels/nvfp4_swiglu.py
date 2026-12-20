"""One SM120 warp per H256 SwiGLU row with BF16 saved state and native FP4 packing."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4QuantConfig
from .nvfp4_quant import NVFP4QuantKernel


@cute.jit
def _load8(t, i):
    return nvvm.inline_ptx_hl(
        "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Uint32] * 4,
        read_only_args=[t.iterator + i],
    )


@dataclass(frozen=True)
class PackSwiGLU(NVFP4QuantKernel):
    mode: str
    warps: int = 4
    config = NVFP4QuantConfig(
        values_per_lane=8, load_bits=128, packed_store_bits=32, scale_layout="mma128"
    )

    @cute.jit
    def __call__(self, x, args, rows: Int32, width: Int32, stream):
        self.kernel(x, *args).launch(
            grid=(rows // self.warps, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, pre, weight_scale, product, packed, scales, factors):
        row = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        start = row * 512 + lane * 8
        g = _load8(pre, start)
        u = _load8(pre, start + 256)
        words = cute.make_rmem_tensor((4,), Uint32)
        values = cute.make_rmem_tensor((8,), Float32)
        peak = Int32(0)
        for pair in cutlass.range_constexpr(4):
            for j in cutlass.range_constexpr(2):
                gate = Float32(Uint16(g[pair] >> (16 * j)).bitcast(BFloat16))
                up = Float32(Uint16(u[pair] >> (16 * j)).bitcast(BFloat16))
                # Match the compiled SiLU division before rounding the product.
                values[2 * pair + j] = gate / (Float32(1.0) + cute.exp(-gate)) * up
            word = nvvm.inline_ptx_hl(
                "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                write_only_types=[Uint32],
                read_only_args=[values[2 * pair + 1], values[2 * pair]],
            )
            words[pair] = word
            # The packer and the MXFP8 backward must see the same rounded product.
            for j in cutlass.range_constexpr(2):
                v = Float32(Uint16(word >> (16 * j)).bitcast(BFloat16))
                values[2 * pair + j] = v
                peak = cutlass.max(peak, v.bitcast(Int32) & 0x7FFFFFFF)
        nvvm.inline_ptx_hl(
            "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                product.iterator + row * 256 + lane * 8,
                words[0],
                words[1],
                words[2],
                words[3],
            ],
        )
        maximum = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
        outer = self._tensor_scale_from_amax(maximum.bitcast(Float32), self.mode)
        if lane == 0:
            factors[row] = outer * weight_scale[0]
        block_max = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
        scale = self._e4m3_scale(block_max.bitcast(Float32) / (Float32(6.0) * outer))
        if lane % 2 == 0:
            col = lane // 2
            offset = (row // 128 * 2 + col // 8) * 1024
            offset += (
                row % 32 * 16 + (row // 32) % 4 * 4 + col % 4 + (col // 4) % 2 * 512
            )
            scales[offset] = scale.bitcast(Uint8)
        inv = self._block_reciprocal(scale, outer)
        code = Uint32(0)
        for j in cutlass.range_constexpr(4):
            bits = self._quantize_pair(values[2 * j] * inv, values[2 * j + 1] * inv)
            code = code | (Uint32(bits) << (8 * j))
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[packed.iterator + row * 128 + lane * 4, code],
        )
