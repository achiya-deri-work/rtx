"""Benchmark exact MS-EDEN dY scatter with longer transactions."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.nvfp4_scale_bits import producer_scale_rtz4
from rtx.kernels.situ_scatter_dy import ScatterRow


@dataclass(frozen=True)
class Packed(ScatterRow):
    group: int = 4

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
        lanes = 32 // self.group
        source = lane % lanes * self.group
        data = cute.make_rmem_tensor(self.group // 2, Uint32)
        for j in cutlass.range_constexpr(self.group // 2):
            lo = cute.arch.shuffle_sync(word, source + 2 * j)
            hi = cute.arch.shuffle_sync(word, source + 2 * j + 1)
            data[j] = Uint32(lo | (hi << 16))
        for j in cutlass.range_constexpr((self.routes + self.group - 1) // self.group):
            dst = cute.arch.shuffle_sync(slot, j * self.group + lane // lanes)
            if dst >= 0:
                ptr = (
                    q.iterator
                    + (dst * self.width + (col // 128) * 128) // 2
                    + source * 2
                )
                if cutlass.const_expr(self.group == 2):
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};", read_only_args=[ptr, data[0]]
                    )
                else:
                    nvvm.inline_ptx_hl(
                        "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                        read_only_args=[ptr, data[0], data[1]],
                    )


@dataclass(frozen=True)
class Wide(ScatterRow):
    vpl: int = 16
    refine: bool = True
    wide: bool = True

    def __post_init__(self):
        if (
            self.width % (self.vpl * 32)
            or self.vpl not in (8, 16)
            or (self.vpl == 8 and self.refine)
        ):
            raise ValueError("Expected whole rows with 8 or 16 values per thread")

    @cute.jit
    def __call__(self, g, args, m: Int32, d: Int32, stream):
        self.kernel(g, args).launch(
            grid=(m * self.width // (self.vpl * self.threads), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, g, args):
        inverse, q, tmp = args[:3]
        start = (
            cute.arch.block_idx()[0] * self.threads + cute.arch.thread_idx()[0]
        ) * self.vpl
        values = cute.make_rmem_tensor(self.vpl, Float32)
        for j in cutlass.range_constexpr(self.vpl // 8):
            offset = start + j * 8
            packed = cute.make_rmem_tensor(4, Uint32)
            if cutlass.const_expr(self.cast):
                if cutlass.const_expr(self.wide):
                    words = nvvm.inline_ptx_hl(
                        "ld.global.v8.f32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                        write_only_types=[Float32] * 8,
                        read_only_args=[g.iterator + offset],
                    )
                else:
                    a = nvvm.inline_ptx_hl(
                        "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                        write_only_types=[Float32] * 4,
                        read_only_args=[g.iterator + offset],
                    )
                    b = nvvm.inline_ptx_hl(
                        "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                        write_only_types=[Float32] * 4,
                        read_only_args=[g.iterator + offset + 4],
                    )
                    words = (*a, *b)
                for i in cutlass.range_constexpr(4):
                    packed[i] = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[words[2 * i], words[2 * i + 1]],
                    )
                nvvm.inline_ptx_hl(
                    "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                    read_only_args=[
                        args[3].iterator + offset,
                        packed[0],
                        packed[1],
                        packed[2],
                        packed[3],
                    ],
                )
            else:
                words = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[g.iterator + offset],
                )
                for i in cutlass.range_constexpr(4):
                    packed[i] = words[i]
            for i in cutlass.range_constexpr(4):
                values[j * 8 + 2 * i] = Float32(Uint16(packed[i]).bitcast(BFloat16))
                values[j * 8 + 2 * i + 1] = Float32(
                    Uint16(packed[i] >> 16).bitcast(BFloat16)
                )
        self.pack(values, q, tmp, start, inverse)

    @cute.jit
    def pack(self, values, q, tmp, start, inverse):
        n = self.vpl
        result = Int32(0)
        size = min(n, 16)
        for group in cutlass.range_constexpr(n // size):
            base = group * size
            peak = Int32(0)
            for j in cutlass.range_constexpr(size):
                peak = cutlass.max(peak, values[base + j].bitcast(Int32) & 0x7FFFFFFF)
            if cutlass.const_expr(size == 8):
                peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
            scale = producer_scale_rtz4(peak.bitcast(Float32))
            denom = scale
            if scale == Float32(0):
                denom = Float32(1)
            # One correctly rounded reciprocal per 16 values. Five-bit
            # divisors keep nonexact quotients away from rounding midpoints.
            # Guard the exponent range for normal estimates and residuals.
            if cutlass.const_expr(self.refine):
                low = Int32(0x7FFFFFFF)
                for l in cutlass.range_constexpr(size):
                    low = cutlass.min(low, values[base + l].bitcast(Int32) & 0x7FFFFFFF)
                if (
                    (low >= Int32(47 << 23))
                    & (scale >= Float32(2.0**-64))
                    & (scale <= Float32(2.0**32))
                ):
                    inv = Float32(1) / scale
                    for l in cutlass.range_constexpr(size):
                        x = values[base + l]
                        values[base + l] = nvvm.inline_ptx_hl(
                            "{.reg .f32 a,b; mul.rn.f32 a, {$r0}, {$r1}; fma.rn.f32 b, a, {$r2}, {$r0}; fma.rn.f32 {$w0}, b, {$r1}, a;}",
                            write_only_types=[Float32],
                            read_only_args=[x, inv, -scale],
                        )
                else:
                    for l in cutlass.range_constexpr(size):
                        values[base + l] /= denom
            xx = cute.make_rmem_tensor(size // 4, Float32)
            xy = cute.make_rmem_tensor(size // 4, Float32)
            stores = cute.make_rmem_tensor(2, Int32)
            for j in cutlass.range_constexpr(size // 8):
                word = Int32(0)
                for s in cutlass.range_constexpr(2):
                    t = 2 * j + s
                    xx[t], xy[t] = Float32(0), Float32(0)
                    for i in cutlass.range_constexpr(2):
                        idx = base + 4 * t + 2 * i
                        if cutlass.const_expr(self.refine):
                            a, b = values[idx], values[idx + 1]
                        else:
                            a, b = values[idx] / denom, values[idx + 1] / denom
                        pair = Int32(self._quantize_pair(a, b))
                        word |= pair << (16 * s + 8 * i)
                        u, v = self._decode_native_pair(pair)
                        if cutlass.const_expr(self.refine):
                            # Pin b-product then a-FMA. Reversing the
                            # contraction can change the rounded BF16 scale.
                            xx1, xy1 = nvvm.inline_ptx_hl(
                                "{.reg .f32 p,q; mul.rn.f32 p, {$r1}, {$r1}; mul.rn.f32 q, {$r1}, {$r3}; fma.rn.f32 {$w0}, {$r0}, {$r0}, p; fma.rn.f32 {$w1}, {$r0}, {$r2}, q;}",
                                write_only_types=[Float32, Float32],
                                read_only_args=[a, b, u, v],
                            )
                            xx[t] += xx1
                            xy[t] += xy1
                        else:
                            xx[t] += a * a + b * b
                            xy[t] += a * u + b * v
                stores[j] = word
            row, col = start // self.width, start % self.width
            lane = cute.arch.lane_idx()
            slot = Int32(-1)
            if lane < self.routes:
                raw = inverse[row * self.routes + lane]
                if (raw >= 0) & (raw < inverse.shape[0]):
                    slot = Int32(raw)
            for rank in cutlass.range_constexpr(self.routes):
                dest = cute.arch.shuffle_sync(slot, rank)
                if dest >= 0:
                    ptr = q.iterator + (dest * self.width + col) // 2
                    if cutlass.const_expr(self.vpl == 8):
                        nvvm.inline_ptx_hl(
                            "st.global.u32 [{$r0}], {$r1};",
                            read_only_args=[ptr, stores[0]],
                        )
                    else:
                        nvvm.inline_ptx_hl(
                            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                            read_only_args=[ptr, stores[0], stores[1]],
                        )
            norm, dot = xx[0] + xx[1], xy[0] + xy[1]
            if cutlass.const_expr(size == 8):
                norm += cute.arch.shuffle_sync_bfly(norm, 1)
                dot += cute.arch.shuffle_sync_bfly(dot, 1)
            else:
                norm += xx[2] + xx[3]
                dot += xy[2] + xy[3]
            if (start + base) % 16 == 0:
                corrected = Float32(0)
                if dot > Float32(0):
                    corrected = scale * (norm / dot)
                rounded = BFloat16(corrected)
                tmp[(start + base) // 16] = rounded
                result = cutlass.max(result, rounded.to(Float32).bitcast(Int32))
