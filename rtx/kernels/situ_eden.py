"""Experimental SM120 SiTU epilogues and paired RHT-128 operand preparation.

Forward uses square or row 4/6. The two adjoints have different reduction axes, so
their gradient payloads are separate even though their source tile is shared.
"""

from functools import lru_cache

import cutlass
from cutlass import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float32,
    Int16,
    Int32,
    Uint8,
    Uint16,
    Uint32,
    cute,
)
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4GemmConfig, NVFP4Problem
from .ms_eden_paired_fp32 import PairedFP32PreparationKernel
from .mxfp8_saved import load_bf4
from .nvfp4_mlp import NVFP4SiTUKernel
from .nvfp4_posthoc import PosthocScaleConfig, PosthocScaleKernel
from .nvfp4_quant import NVFP4QuantKernel
from .nvfp4_scale_bits import producer_scale_rtz4


class Codec:
    refine = False
    vector_signs = False
    pair_butterfly = PairedFP32PreparationKernel.pair_butterfly

    @cute.jit
    def wide_rotate(self, values, signs):
        n = self.vpl
        lane = cute.arch.lane_idx() % (128 // n)
        for j in cutlass.range_constexpr(n // 4):
            if cutlass.const_expr(self.vector_signs):
                words = nvvm.inline_ptx_hl(
                    "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Float32, Float32, Float32, Float32],
                    read_only_args=[signs.iterator + lane * n + 4 * j],
                )
            for k in cutlass.range_constexpr(4):
                i = 4 * j + k
                coin = (
                    words[k]
                    if cutlass.const_expr(self.vector_signs)
                    else signs[lane * n + i]
                )
                sign = Float32(-1)
                if coin >= Float32(0.5):
                    sign = Float32(1)
                values[i] *= sign
        for pair in cutlass.range_constexpr(n // 2):
            x, y = values[2 * pair], values[2 * pair + 1]
            values[2 * pair], values[2 * pair + 1] = x + y, x - y
        for level in cutlass.range_constexpr(1, n.bit_length() - 1):
            step = 1 << level
            for p in cutlass.range_constexpr(n // 4):
                lo = p * 2 // step * (step * 2) + p * 2 % step
                hi = lo + step
                if cutlass.const_expr(self.ptx_pairs):
                    a, b, c, d = self.pair_butterfly(
                        values[lo], values[lo + 1], values[hi], values[hi + 1]
                    )
                    values[lo], values[lo + 1], values[hi], values[hi + 1] = a, b, c, d
                else:
                    for j in cutlass.range_constexpr(2):
                        a, b = values[lo + j], values[hi + j]
                        values[lo + j], values[hi + j] = a + b, a - b
        for level in cutlass.range_constexpr(8 - n.bit_length()):
            sign = (
                Int32(0x3F800000) | ((lane & (1 << level)) << (31 - level))
            ).bitcast(Float32)
            for j in cutlass.range_constexpr(n):
                values[j] = (
                    cute.arch.shuffle_sync_bfly(values[j], 1 << level)
                    + sign * values[j]
                )
        for j in cutlass.range_constexpr(n):
            values[j] *= Float32(0.08838834764831845)

    @cute.jit
    def wide_eden(self, values, signs, packed, tmp, start):
        n = self.vpl
        self.wide_rotate(values, signs)
        # Preserve four-value subtrees in the correction, including rounding order.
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
                if cutlass.const_expr(self.refine):
                    stores[j] = word
                else:
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[
                            packed.iterator + (start + base) // 2 + 4 * j,
                            word,
                        ],
                    )
            if cutlass.const_expr(self.refine):
                nvvm.inline_ptx_hl(
                    "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                    read_only_args=[
                        packed.iterator + (start + base) // 2,
                        stores[0],
                        stores[1],
                    ],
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
        return result

    _quantize_pair = NVFP4QuantKernel._quantize_pair
    _decode_native_pair = NVFP4QuantKernel._decode_native_pair
    _e4m3_scale = NVFP4QuantKernel._e4m3_scale

    @cute.jit
    def transform_values(self, values):
        a, b, c, d = values[0], values[1], values[2], values[3]
        a, b, c, d = a + b, a - b, c + d, c - d
        values[0], values[1], values[2], values[3] = a + c, b + d, a - c, b - d
        lane = cute.arch.lane_idx()
        for level in cutlass.range_constexpr(5):
            # Multiply by exactly +/-1 so each butterfly has one rounding.
            sign = (
                Int32(0x3F800000) | ((lane & (1 << level)) << (31 - level))
            ).bitcast(Float32)
            for j in cutlass.range_constexpr(4):
                other = cute.arch.shuffle_sync_bfly(values[j], 1 << level)
                values[j] = other + sign * values[j]

    @cute.jit
    def store4(self, q, start, word):
        nvvm.inline_ptx_hl(
            "st.global.u16 [{$r0}], {$r1};",
            read_only_args=[q.iterator + start // 2, Int16(word)],
        )

    @cute.jit
    def _peak(self, values, square: cutlass.Constexpr):
        peak = Int32(0)
        for i in cutlass.range_constexpr(cute.size(values)):
            peak = cutlass.max(peak, values[i].bitcast(Int32) & 0x7FFFFFFF)
        if cutlass.const_expr(square):
            peak = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
        elif cutlass.const_expr(cute.size(values) == 8):
            peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 16))
        else:
            for i in cutlass.range_constexpr(2):
                peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1 << i))
        return peak.bitcast(Float32)

    @cute.jit
    def _local_candidate(self, values, factor):
        loss = Float32(0)
        word = Int32(0)
        inv = Float32(1) / factor
        for j in cutlass.range_constexpr(cute.size(values) // 2):
            a, b = values[2 * j], values[2 * j + 1]
            pair = Int32(self._quantize_pair(a * inv, b * inv))
            word |= (pair & 255) << (8 * j)
            u, v = self._decode_native_pair(pair)
            da, db = a - u * factor, b - v * factor
            loss += da * da + db * db
        return loss, word

    @cute.jit
    def _candidate(self, values, factor, square: cutlass.Constexpr):
        loss, word = self._local_candidate(values, factor)
        if cutlass.const_expr(not square and cute.size(values) == 8):
            loss += cute.arch.shuffle_sync_bfly(loss, 16)
        else:
            for i in cutlass.range_constexpr(5 if square else 2):
                loss += cute.arch.shuffle_sync_bfly(loss, 1 << i)
        return loss, word

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, square)
        s6 = self._e4m3_scale(peak / (Float32(6) * outer))
        s4 = self._e4m3_scale(peak / (Float32(4) * outer))
        e6, word = self._candidate(values, s6.to(Float32) * outer, square)
        e4, alt = self._candidate(values, s4.to(Float32) * outer, square)
        scale = s6.bitcast(Uint8)
        if e4 < e6:
            scale, word = s4.bitcast(Uint8), alt
        return word, scale

    @cute.jit
    def scale_offset(self, idx, width):
        row, block = idx // width, idx % width // 16
        return (
            ((row // 128) * (width // 128) + block // 8) * 1024
            + (block // 4 % 2) * 512
            + (row % 32) * 16
            + (row // 32 % 4) * 4
            + block % 4
        )

    @cute.jit
    def forward_store(
        self, values, outer, q, s, row, col, width, native: cutlass.Constexpr
    ):
        word, scale = self.encode46(values, outer, self.square)
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (row * width + col) // 2, word],
        )
        if col % 16 == 0:
            if cutlass.const_expr(native):
                s[self.scale_offset(row * width + col, width)] = scale
            else:
                s[row * (width // 16) + col // 16] = scale

    @cute.jit
    def rotate(self, values, signs):
        lane = cute.arch.lane_idx()
        for j in cutlass.range_constexpr(4):
            # Both explicit Rademacher signs and batched uniform draws use
            # the same threshold. This removes eight sign conversion kernels.
            coin = signs[4 * lane + j]
            sign = Float32(-1)
            if coin >= Float32(0.5):
                sign = Float32(1)
            values[j] *= sign
        self.transform_values(values)
        for j in cutlass.range_constexpr(4):
            values[j] *= Float32(0.08838834764831845)

    @cute.jit
    def eden(self, values, signs, packed, tmp, start):
        # Correct the *chosen* direction before stochastic rounding. Scale-only
        # finalization is shared with the existing RTX E8M4 implementation.
        self.rotate(values, signs)
        scale = producer_scale_rtz4(self._peak(values, False))
        denom = scale
        if scale == Float32(0):
            denom = Float32(1)
        word = Int32(0)
        xx, xy = Float32(0), Float32(0)
        for i in cutlass.range_constexpr(2):
            a, b = values[2 * i] / denom, values[2 * i + 1] / denom
            pair = Int32(self._quantize_pair(a, b))
            word |= pair << (8 * i)
            u, v = self._decode_native_pair(pair)
            xx += a * a + b * b
            xy += a * u + b * v
        self.store4(packed, start, word)
        for i in cutlass.range_constexpr(2):
            xx += cute.arch.shuffle_sync_bfly(xx, 1 << i)
            xy += cute.arch.shuffle_sync_bfly(xy, 1 << i)
        if start % 16 == 0:
            corrected = Float32(0)
            if xy > Float32(0):
                corrected = scale * (xx / xy)
            tmp[start // 16] = BFloat16(corrected)


class Prepare(Codec):
    ptx_pairs = False

    def __init__(
        self, mode, rows=0, groups=0, cols=32, aligned=True, vpl=4, pack_scales=False
    ):
        if vpl not in (4, 8, 16) or cols % vpl:
            raise ValueError("Invalid SiTU transpose layout")
        self.vpl = vpl
        self.pack_scales = pack_scales
        self.cols = cols
        self.aligned = aligned
        self.observe = mode.endswith("_observe")
        mode = mode.removesuffix("_observe")
        self.interleaved = mode.endswith(("_gu", "gu_row"))
        self.coalesced = mode in ("linear_native_row", "linear_gu_row")
        mode = mode.removesuffix("_gu")
        self.joint = rows > 0
        self.extra = 0
        if self.joint:
            layout = "mma128" if mode in ("partner_z", "partner_dw") else "row_major"
            self.rounder = PosthocScaleKernel(
                rows, groups, PosthocScaleConfig(layout=layout, blocks=1024)
            )
            self.extra = self.rounder.blocks
            if pack_scales:
                self.extra = min(self.extra, rows * groups // 512)

        self.linear = mode.startswith("linear_")
        mode = mode.removeprefix("linear_")
        self.square = not mode.endswith("_row")
        mode = mode.removesuffix("_row")
        self.mode = "down" if mode in ("gu", "native") else mode

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        elems = 256 if cutlass.const_expr(self.mode in ("input", "down")) else 128
        if cutlass.const_expr(
            self.mode in ("partner", "partner_dw", "partner_z", "partner_down", "dw")
        ):
            elems = 32 * self.cols
        self.kernel(x, args, m, k).launch(
            grid=(m * k // (4 * elems) + self.extra, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        warp = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.mode in ("input", "down")):
            outer, q, s, equalizer = args[0], args[1], args[2], args[3]
            if cutlass.const_expr(self.coalesced):
                # Each warp writes 16 adjacent bytes of an MMA scale block.
                # The corresponding data are 64 values in four rows 32 apart.
                tile = warp // 64
                row = tile // (k // 128) * 128 + warp // 2 % 32 + lane % 16 // 4 * 32
                col = (
                    tile % (k // 128) * 128
                    + warp % 2 * 64
                    + lane % 4 * 16
                    + lane // 16 * 8
                )
            elif cutlass.const_expr(self.linear):
                # Each half warp walks 16 consecutive groups. Lanes 16
                # apart still share one 4/6 decision and the same loss tree.
                index = warp * 256 + lane % 16 * 16 + lane // 16 * 8
                row, col = index // k, index % k
            else:
                row = warp // (k // 16) * 16 + lane % 16
                col = warp % (k // 16) * 16 + lane // 16 * 8
            values = cute.make_rmem_tensor(8, Float32)
            source = row
            if cutlass.const_expr(self.interleaved):
                # Logical gate and up become pairs only in the packed copy.
                source = row // 2 + row % 2 * (m // 2)
            if cutlass.const_expr(self.coalesced and self.aligned):
                words = nvvm.inline_ptx_hl(
                    "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32, Uint32, Uint32, Uint32],
                    read_only_args=[x.iterator + source * k + col],
                )
                for j in cutlass.range_constexpr(4):
                    values[2 * j] = (
                        Uint16(words[j]).bitcast(BFloat16).to(Float32)
                        / equalizer[source]
                    )
                    values[2 * j + 1] = (
                        Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
                        / equalizer[source]
                    )
            else:
                for i in cutlass.range_constexpr(8):
                    values[i] = x[source * k + col + i].to(Float32) / equalizer[source]
            if cutlass.const_expr(self.coalesced):
                word, scale = self.encode46(values, outer[0], False)
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[q.iterator + (row * k + col) // 2, word],
                )
                if lane < 16:
                    s[
                        warp // 64 * 1024 + warp % 2 * 512 + warp // 2 % 32 * 16 + lane
                    ] = scale
            else:
                self.forward_store(
                    values, outer[0], q, s, row, col, k, self.mode == "down"
                )
            if cutlass.const_expr(self.observe):
                # One nonnegative maximum per 256 values. Sharding limits
                # contention, and no current output depends on this reduction.
                peak = self._peak(values, True)
                if lane == 0:
                    cute.arch.atomic_fmax(
                        args[4].iterator + warp % 256, peak, sign_bit=False, scope="gpu"
                    )
        elif cutlass.const_expr(self.mode == "dx"):
            signs, q, tmp = args
            start = warp * 128 + lane * 4
            values = cute.make_rmem_tensor(4, Float32)
            if cutlass.const_expr(self.aligned):
                loaded = load_bf4(x, start)
                for j in cutlass.range_constexpr(4):
                    values[j] = loaded[j]
            else:
                for j in cutlass.range_constexpr(4):
                    values[j] = x[start + j].to(Float32)
            self.eden(values, signs, q, tmp, start)
        else:
            block = cute.arch.block_idx()[0]
            if cutlass.const_expr(self.joint):
                if block < self.extra:
                    tmp, maximum, uniforms, dst, factors = args[5:]
                    idx = block * 128 + cute.arch.thread_idx()[0]
                    scale = self.rounder.tensor_scale(maximum)
                    if idx == 0:
                        factors[0] = scale
                        factors[1] = args[1][0] * Float32(32)
                    if cutlass.const_expr(self.pack_scales):
                        self.round4(tmp, scale, uniforms, dst, idx)
                    else:
                        for i in cutlass.range(
                            idx,
                            self.rounder.rows * self.rounder.groups,
                            self.extra * 128,
                            unroll=1,
                        ):
                            self.rounder.finalize_one(
                                tmp,
                                cute.recast_tensor(dst, Float8E4M3FN),
                                i,
                                scale,
                                uniforms[i],
                            )
                else:
                    self.transpose(x, args, m, k, block - self.extra)
            else:
                self.transpose(x, args, m, k, block)

    @cute.jit
    def round4(self, tmp, scale, uniforms, dst, idx):
        # Positive E4M3 codes have 8 points per binade above 2^-6.
        # Multiplying by the reciprocal power-of-two spacing puts adjacent
        # codes one unit apart, including the subnormal interval.
        for i in cutlass.range(
            idx * 4, self.rounder.rows * self.rounder.groups, self.extra * 512, unroll=1
        ):
            word = Int32(0)
            src = load_bf4(tmp, i)
            coins = nvvm.inline_ptx_hl(
                "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Float32, Float32, Float32, Float32],
                read_only_args=[uniforms.iterator + i],
            )
            for j in cutlass.range_constexpr(4):
                val = cute.arch.fmin(src[j] / scale, Float32(448))
                exponent = cutlass.max(val.bitcast(Int32) >> 23, Int32(121))
                steps = val * ((Int32(257) - exponent) << 23).bitcast(Float32)
                whole = Int32(steps)
                code = (exponent - 121) * 8 + whole
                if coins[j] < steps - whole.to(Float32):
                    code += 1
                word |= code << (8 * j)
            offset = i
            if cutlass.const_expr(self.rounder.config.layout == "mma128"):
                offset = self.scale_offset(i * 16, self.rounder.groups * 16)
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[dst.iterator + offset, word],
            )

    @cute.jit
    def transpose(self, x, args, m, k, block):
        # Send adjacent source rows to distinct banks on the write. Undo
        # the XOR on the transposed read before the 128-point butterfly.
        cols = self.cols
        steps = cols // 8
        bank_step = 64 // cols
        row0, col0 = block // (k // cols) * 128, block % (k // cols) * cols
        tid = cute.arch.thread_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((128, cols), stride=(cols + 1, 1))
        )
        for i in cutlass.range_constexpr(steps):
            r, c = tid // steps + i * (128 // steps), tid % steps * 8
            source = row0 + r
            if cutlass.const_expr(self.interleaved):
                # Restore logical row order before the paired RHT, so the
                # random sign for each gate/up component stays unchanged.
                source = 2 * source if source < m // 2 else 2 * source - m + 1
            offset = source * k + col0 + c
            sr = ((r // 4) ^ ((r % 4) * bank_step)) + r % 4 * 32
            if cutlass.const_expr(self.mode != "dw"):
                scales, outer, signs, q, s = args[:5]
                idx = offset // 16
                if cutlass.const_expr(self.mode in ("partner_z", "partner_down")):
                    idx = self.scale_offset(offset, k)
                factor = scales[idx].bitcast(Float8E4M3FN).to(Float32) * outer[0]
                words = nvvm.inline_ptx_hl(
                    "ld.global.b32 {$w0}, [{$r0}];",
                    write_only_types=[Uint32],
                    read_only_args=[x.iterator + offset // 2],
                )
                for j in cutlass.range_constexpr(4):
                    a, b = self._decode_native_pair(Int32(words >> (8 * j)))
                    scratch[sr, c + j * 2], scratch[sr, c + j * 2 + 1] = (
                        a * factor,
                        b * factor,
                    )
            else:
                signs, q, tmp = args
                if cutlass.const_expr(self.aligned):
                    for idx in cutlass.range_constexpr(2):
                        loaded = load_bf4(x, offset + 4 * idx)
                        for j in cutlass.range_constexpr(4):
                            scratch[sr, c + 4 * idx + j] = loaded[j]
                else:
                    for j in cutlass.range_constexpr(8):
                        scratch[sr, c + j] = x[offset + j].to(Float32)
        cute.arch.sync_threads()
        n = self.vpl
        for i in cutlass.range(0, cols // n, unroll=1):
            position = (i * 128 + tid) * n
            dest, base = position // 128, position % 128
            start = (col0 + dest) * m + row0 + base
            values = cute.make_rmem_tensor(n, Float32)
            for j in cutlass.range_constexpr(n):
                values[j] = scratch[
                    ((base + j) // 4 ^ (bank_step * (j % 4))) + 32 * (j % 4), dest
                ]
            if cutlass.const_expr(self.mode == "dw"):
                if cutlass.const_expr(n == 4):
                    self.eden(values, signs, q, tmp, start)
                else:
                    self.wide_eden(values, signs, q, tmp, start)
            else:
                if cutlass.const_expr(n == 4):
                    self.rotate(values, signs)
                    word, scale = self.encode46(values, outer[0] * Float32(32), False)
                    self.store4(q, start, word)
                else:
                    self.wide_rotate(values, signs)
                    scale = self.wide_fit(values, outer[0] * Float32(32), q, start)
                if start % 16 == 0:
                    if cutlass.const_expr(self.mode in ("partner_dw", "partner_z")):
                        s[self.scale_offset(start, m)] = scale
                    else:
                        s[start // 16] = scale

    @cute.jit
    def wide_candidate(self, values, factor):
        # Match the original tree of four 4-value losses at every precision.
        inv = Float32(1) / factor
        parts = cute.make_rmem_tensor(self.vpl // 4, Float32)
        words = cute.make_rmem_tensor(self.vpl // 8, Int32)
        for j in cutlass.range_constexpr(self.vpl // 8):
            word = Int32(0)
            for half in cutlass.range_constexpr(2):
                t = 2 * j + half
                loss = Float32(0)
                for i in cutlass.range_constexpr(2):
                    a, b = values[4 * t + 2 * i], values[4 * t + 2 * i + 1]
                    pair = Int32(self._quantize_pair(a * inv, b * inv))
                    word |= pair << (16 * half + 8 * i)
                    u, v = self._decode_native_pair(pair)
                    da, db = a - u * factor, b - v * factor
                    loss += da * da + db * db
                parts[t] = loss
            words[j] = word
        total = parts[0] + parts[1]
        if cutlass.const_expr(self.vpl == 8):
            total += cute.arch.shuffle_sync_bfly(total, 1)
        else:
            total += parts[2] + parts[3]
        return total, words

    @cute.jit
    def wide_fit(self, values, outer, q, start):
        peak = Int32(0)
        for j in cutlass.range_constexpr(self.vpl):
            peak = cutlass.max(peak, values[j].bitcast(Int32) & 0x7FFFFFFF)
        if cutlass.const_expr(self.vpl == 8):
            peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
        s6 = self._e4m3_scale(peak.bitcast(Float32) / (Float32(6) * outer))
        s4 = self._e4m3_scale(peak.bitcast(Float32) / (Float32(4) * outer))
        e6, w6 = self.wide_candidate(values, s6.to(Float32) * outer)
        e4, w4 = self.wide_candidate(values, s4.to(Float32) * outer)
        scale = s6.bitcast(Uint8)
        if e4 < e6:
            scale = s4.bitcast(Uint8)
        for j in cutlass.range_constexpr(self.vpl // 8):
            word = w6[j]
            if e4 < e6:
                word = w4[j]
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[q.iterator + start // 2 + 4 * j, word],
            )
        return scale


@lru_cache(maxsize=16)
def prepare(mode, rows=0, groups=0, cols=32, aligned=True, vpl=4, pack_scales=False):
    return Prepare(mode, rows, groups, cols, aligned, vpl, pack_scales)


class Fused(NVFP4SiTUKernel, Codec):
    """One CTA owns both 128-wide reduction axes of a derivative tile."""

    wide_exchange = False

    def __init__(self, problem, config, mode):
        super().__init__(problem, config, 1, 1, 4.0, 25.0)
        self.square = not mode.endswith("_row")
        mode = mode.removesuffix("_row")
        self.staged_gate = mode in ("gate_staged", "gate_tma")
        self.stripe = mode == "gate_stripe" or self.staged_gate
        if self.stripe:
            mode = "gate"
        self.refine = mode.endswith("_refine")
        mode = mode.removesuffix("_refine")
        self.vector_signs = mode.endswith("_vec")
        mode = mode.removesuffix("_vec")
        self.wide_exchange = mode.endswith("_bank")
        mode = mode.removesuffix("_bank")
        self.partials = mode.endswith("_max")
        mode = mode.removesuffix("_max")
        self.vpl = int(mode.split("_v")[1].split("_")[0]) if "_v" in mode else 4
        self.ptx_pairs = mode.endswith("_pair")
        mode = mode.split("_v")[0]
        self.xor_exchange = self.wide_exchange or mode.endswith("_xor")
        mode = mode.removesuffix("_xor")
        self.keep_derivative = mode == "adjoint_keep"
        mode = mode.removesuffix("_keep")
        self.mode = mode
        self.glu_interleaved_operands = mode != "gate" or config.scale_role == "tma"
        self.glu_scratch_elems = {"gate": 128 * 64, "adjoint": 128 * 129, "restore": 0}[
            mode
        ]

    @cute.jit
    def emit(self, values, signs, packed, tmp, start):
        if cutlass.const_expr(self.vpl == 4):
            self.eden(values, signs, packed, tmp, start)
            return Int32(0)
        else:
            return self.wide_eden(values, signs, packed, tmp, start)

    @cute.jit
    def exchange_column(self, row, col):
        # Layout is bijective within a row. Fold the high column bits into
        # the bank index and disperse consecutive four-row bundles.
        if cutlass.const_expr(self.wide_exchange):
            return ((col & 12) << 3) | (
                ((col & 3) << 3)
                ^ (col >> 4)
                ^ (col & 6)
                ^ ((row & 3) << 3)
                ^ ((row >> 2) & 1)
                ^ (row >> 4)
            )
        elif cutlass.const_expr(self.xor_exchange):
            return ((col & 3) << 5) | (
                (col >> 2)
                ^ ((col & 2) << 3)
                ^ ((row >> 1) & 30)
                ^ (row >> 6)
                ^ ((row & 3) << 2)
            )
        else:
            return col

    @cute.jit
    def gate_column(self, row, col):
        # Keep the column high bits. Fold a group of eight writer
        # rows and the four reader groups into the low five bank bits.
        if cutlass.const_expr(self.stripe):
            return col ^ ((row & 7) << 2) ^ ((col >> 3) & 3)
        else:
            return col

    @cute.jit
    def _gate_group(self, scratch, r, c, q, s, at, h):
        # Keep the two original eight-value loss trees and their final sum.
        # This avoids shuffling three reductions and allows one 64-bit store.
        a = cute.make_rmem_tensor(8, Float32)
        b = cute.make_rmem_tensor(8, Float32)
        peak = Int32(0)
        for j in cutlass.range_constexpr(8):
            a[j] = scratch[r, self.gate_column(r, c + j)]
            b[j] = scratch[r, self.gate_column(r, c + 8 + j)]
            peak = cutlass.max(peak, a[j].bitcast(Int32) & 0x7FFFFFFF)
            peak = cutlass.max(peak, b[j].bitcast(Int32) & 0x7FFFFFFF)
        outer = Float32(0.0625)
        s6 = self._e4m3_scale(peak.bitcast(Float32) / (Float32(6) * outer))
        s4 = self._e4m3_scale(peak.bitcast(Float32) / (Float32(4) * outer))
        a6, lo = self._local_candidate(a, s6.to(Float32) * outer)
        b6, hi = self._local_candidate(b, s6.to(Float32) * outer)
        a4, alt_lo = self._local_candidate(a, s4.to(Float32) * outer)
        b4, alt_hi = self._local_candidate(b, s4.to(Float32) * outer)
        code = s6.bitcast(Uint8)
        if a4 + b4 < a6 + b6:
            code, lo, hi = s4.bitcast(Uint8), alt_lo, alt_hi
        s[self.scale_offset(at, h)] = code
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + at // 2, lo, hi],
        )

    @cute.jit
    def _glu_epilogue(
        self,
        storage,
        acc,
        coords,
        out,
        aux,
        bm,
        bn,
        tidx,
        tma_out,
        tma_out_tensor,
        out_layout,
        work_slot,
    ):
        factors, equalizer = aux[0], aux[1]
        factor = factors[0] * factors[1]
        workers = self.config.num_mma_warps * 32
        if cutlass.const_expr(self.mode == "gate"):
            q, s = aux[2], aux[3]
            h = self.problem.n // 2
            scratch = storage.glu_scratch.get_tensor(
                cute.make_layout((128, 64), stride=(64, 1))
            )
            if tidx < workers:
                for i in cutlass.range_constexpr(cute.size(acc) // 2):
                    row, col = coords[2 * i][0], coords[2 * i][1] // 2
                    scale = factor * equalizer[row]
                    gate, up = acc[2 * i] * scale, acc[2 * i + 1] * scale
                    # Each 8x8 block of BF16 gate/up pairs is contiguous.
                    # Adjoint lanes load two pairs at a time.
                    at = (row // 8) * h * 8 + (col // 8) * 64 + row % 8 * 8 + col % 8
                    word = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[gate, up],
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[out.iterator + at * 2, word],
                    )
                    z, _, _ = self._values(gate, up)
                    lr = row - bm * 128
                    scratch[lr, self.gate_column(lr, col - bn * 64)] = z
            cute.arch.sync_threads()
            if cutlass.const_expr(self.staged_gate):
                if tidx < workers:
                    for i in cutlass.range_constexpr(16 // self.config.num_mma_warps):
                        index = i * workers + tidx
                        r, c = index // 4, index % 4 * 16
                        at = (bm * 128 + r) * h + bn * 64 + c
                        self._gate_group(scratch, r, c, q, s, at, h)
            elif tidx < workers:
                for i in cutlass.range(
                    0, 32 // self.config.num_mma_warps, unroll=2 if self.stripe else 1
                ):
                    tile = i * self.config.num_mma_warps + tidx // 32
                    r, c = (
                        tile // 4 * 16 + tidx % 16,
                        tile % 4 * 16 + tidx // 16 % 2 * 8,
                    )
                    if cutlass.const_expr(self.stripe):
                        # Four rows per warp, lanes 16 apart still share
                        # one 1x16 scale. Square scales need the old layout.
                        r = tile * 4 + (tidx // 4) % 4
                        c = tidx % 4 * 16 + (tidx // 16) % 2 * 8
                    v = cute.make_rmem_tensor(8, Float32)
                    for j in cutlass.range_constexpr(8):
                        v[j] = scratch[r, self.gate_column(r, c + j)]
                    self.forward_store(
                        v, Float32(0.0625), q, s, bm * 128 + r, bn * 64 + c, h, True
                    )
            cute.arch.sync_threads()
        elif cutlass.const_expr(self.mode == "adjoint"):
            pre, sx, sw, tmpx, qw, tmpw = aux[2], aux[3], aux[4], aux[5], aux[6], aux[7]
            m, h = self.problem.m, self.problem.n
            # Padding avoids 32-way column conflicts during the token rotation.
            scratch = storage.glu_scratch.get_tensor(
                cute.make_layout(
                    (128, 128), stride=(128 if self.xor_exchange else 129, 1)
                )
            )
            peak_x, peak_w = Int32(0), Int32(0)
            for half in cutlass.range_constexpr(2):
                if tidx < workers:
                    pairs = cute.make_rmem_tensor(cute.size(acc), Uint32)
                    if cutlass.const_expr(not self.keep_derivative or half == 0):
                        for j in cutlass.range_constexpr(cute.size(acc) // 2):
                            rr, cc = coords[2 * j][0], coords[2 * j][1]
                            at = (
                                (rr // 8) * h * 8 + (cc // 8) * 64 + rr % 8 * 8 + cc % 8
                            )
                            pairs[2 * j], pairs[2 * j + 1] = nvvm.inline_ptx_hl(
                                "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
                                write_only_types=[Uint32, Uint32],
                                read_only_args=[pre.iterator + at * 2],
                            )
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        row, col = coords[i][0], coords[i][1]
                        if cutlass.const_expr(self.keep_derivative and half == 1):
                            value = acc[i]
                        else:
                            g, u = (
                                Uint16(pairs[i]).bitcast(BFloat16).to(Float32),
                                Uint16(pairs[i] >> 16).bitcast(BFloat16).to(Float32),
                            )
                            _, dg, du = self._values(g, u)
                            jac = dg if cutlass.const_expr(half == 0) else du
                            dz = acc[i] * factor
                            value = (dz * jac) * equalizer[row]
                            if cutlass.const_expr(self.keep_derivative):
                                # The accumulator fragment is dead after dGate. Keep dUp
                                # in its registers across the two paired rotations.
                                acc[i] = (dz * du) * equalizer[row]
                        lr, lc = row - bm * 128, col - bn * 128
                        scratch[lr, self.exchange_column(lr, lc)] = value
                cute.arch.sync_threads()
                if tidx < workers:
                    for i in cutlass.range(
                        0, 16384 // (workers * self.vpl), unroll=2 if self.refine else 1
                    ):
                        idx = (i * workers + tidx) * self.vpl
                        r, c = idx // 128, idx % 128
                        a = cute.make_rmem_tensor(self.vpl, Float32)
                        b = cute.make_rmem_tensor(self.vpl, Float32)
                        for j in cutlass.range_constexpr(self.vpl):
                            a[j] = scratch[r, self.exchange_column(r, c + j)]
                            b[j] = scratch[c + j, self.exchange_column(c + j, r)]
                        px = self.emit(
                            a,
                            sx,
                            out,
                            tmpx,
                            (bm * 128 + r) * (2 * h) + half * h + bn * 128 + c,
                        )
                        pw = self.emit(
                            b,
                            sw,
                            qw,
                            tmpw,
                            (half * h + bn * 128 + r) * m + bm * 128 + c,
                        )
                        if cutlass.const_expr(self.partials):
                            peak_x = cutlass.max(peak_x, px)
                            peak_w = cutlass.max(peak_w, pw)
                cute.arch.sync_threads()
            if cutlass.const_expr(self.partials):  # noqa: SIM102
                if tidx < workers:
                    px = nvvm.redux_sync(peak_x, nvvm.ReductionKind.MAX, Int32(-1))
                    pw = nvvm.redux_sync(peak_w, nvvm.ReductionKind.MAX, Int32(-1))
                    if tidx % 32 == 0:
                        index = (
                            bm * (h // 128) + bn
                        ) * self.config.num_mma_warps + tidx // 32
                        aux[8][index] = px.bitcast(Float32)
                        aux[9][index] = pw.bitcast(Float32)
        else:
            if tidx < workers:
                for i in cutlass.range_constexpr(cute.size(acc)):
                    row, col = coords[i][0], coords[i][1]
                    out[row, col] = BFloat16(acc[i] * factor / equalizer[row])


def schedule(mode, warps=8):
    small = mode.startswith("adjoint")
    native = mode == "gate_tma_row"
    staged = mode == "gate_staged_row"
    swizzle = "32b" if small else "64b"
    return NVFP4GemmConfig(
        tile_k=64 if small else 128,
        stages=3 if native else 2,
        scale_role="tma" if native else "consumers",
        scale_layout="mma128" if native else "row_major",
        k_tile_unroll=4 if staged or native else 1,
        scale_recycle="staged" if staged else "barrier",
        atom_layout_m=warps // 2,
        epilogue="direct",
        store_vec=1,
        a_swizzle=swizzle,
        b_swizzle=swizzle,
    )


@lru_cache(maxsize=96)
def compile_fused(m, n, k, mode, warps):
    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def vector(t, size):
        return cute.runtime.make_fake_tensor(t, (size,), stride=(1,), assumed_align=4)

    from .nvfp4_gemm import _fake_nvfp4_scales

    cfg = schedule(mode, warps)
    p = NVFP4Problem(m, n, k)
    error = cfg.rejection(p)
    if error:
        raise ValueError(error)
    args = (vector(Float32, 2), vector(Float32, m))
    out = matrix(BFloat16, m, n)
    if mode.startswith("gate"):
        args += (vector(Uint8, m * n // 4), vector(Uint8, m * n // 32))
    if mode.startswith("adjoint"):
        out = vector(Uint8, m * n)
        args += (
            matrix(BFloat16, m, 2 * n),
            vector(Float32, 128),
            vector(Float32, 128),
            vector(BFloat16, m * n // 8),
            vector(Uint8, m * n),
            vector(BFloat16, m * n // 8),
        )
    if mode.endswith("_max"):
        args += (
            vector(Float32, m * n // 16384 * warps),
            vector(Float32, m * n // 16384 * warps),
        )
    return cute.compile(
        Fused(p, cfg, mode),
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, n, k),
        _fake_nvfp4_scales(m, k, cfg),
        _fake_nvfp4_scales(n, k, cfg),
        out,
        args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
