"""SM120 H256 SwiGLU with native FP4 rows and BF16 or MXFP8 saved state."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4QuantConfig
from .mxfp8_saved import quantize_store4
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
        words = self.pack_row(row, lane, pre, weight_scale, packed, scales, factors)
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

    @cute.jit
    def pack_row(self, row, lane, pre, weight_scale, packed, scales, factors):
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
        return words


@dataclass(frozen=True)
class PackSwiGLUDual(PackSwiGLU):
    """Emit NVFP4 rows and independent MXFP8 dW columns from the same BF16 values."""

    warps: int = 16
    slots: int = 512

    @cute.jit
    def __call__(self, x, args, rows: Int32, width: Int32, stream):
        self.kernel(x, *args).launch(
            grid=(rows // 32, 1, 1), block=(self.warps * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, pre, weight_scale, packed, scales, factors, pt, spt):
        panel = cute.arch.block_idx()[0]
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        # Each CTA stages 32 H256 rows in 16 KiB. XOR the eight groups
        # of four rows into the bank index for the transposed reads.
        buf = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout((4096,))
        )
        for i in cutlass.range(32 // self.warps, unroll=1):
            r = warp + i * self.warps
            row = panel * 32 + r
            words = self.pack_row(row, lane, pre, weight_scale, packed, scales, factors)
            for j in cutlass.range_constexpr(4):
                buf[j * 1024 + r * 32 + (lane ^ (r // 4))] = words[j]
        cute.arch.sync_threads()
        # Eight lanes now own one column of 32 tokens within one expert.
        expert = panel // (self.slots // 32)
        group = panel % (self.slots // 32)
        for part in cutlass.range_constexpr(32 // self.warps):
            task = warp + part * self.warps
            pair = task // 8
            segment = task % 8 + (lane // 8) * 8
            col = segment * 8 + 2 * pair
            r = lane % 8 * 4
            z = cute.make_rmem_tensor((4,), Uint32)
            for j in cutlass.range_constexpr(4):
                z[j] = buf[pair * 1024 + (r + j) * 32 + (segment ^ (r // 4))]
            for p in cutlass.range_constexpr(2):
                v = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    v[j] = Float32(Uint16(z[j] >> (16 * p)).bitcast(BFloat16))
                dest = (expert * 256 + col + p) * self.slots + group * 32 + r
                code, _ = quantize_store4(v, pt, dest)
                if lane % 8 == 0:
                    spt[dest // 32] = code
