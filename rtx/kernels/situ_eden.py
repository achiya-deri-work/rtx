"""Experimental SM120 SiTU epilogues and paired RHT operand preparation.

Forward uses square or row 4/6. The two adjoints have different reduction axes, so
their gradient payloads are separate even though their source tile is shared.
"""

from dataclasses import dataclass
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
from .eden_inverse import divide, split_inverse
from .ms_eden_paired_fp32 import PairedFP32PreparationKernel
from .mxfp8_saved import load_bf4
from .nvfp4_mlp import NVFP4SiTUKernel
from .nvfp4_posthoc import PosthocScaleConfig, PosthocScaleKernel
from .nvfp4_quant import NVFP4QuantKernel
from .nvfp4_scale_bits import producer_scale_rtz4


def vector_load_ptx(width: int, kind: str, evict_first: bool) -> str:
    """Generate a last-use hint only for an explicitly selected schedule."""
    dest = ", ".join(f"{{$w{i}}}" for i in range(width))
    args = f"v{width}.{kind} {{ {dest} }}, [{{$r0}}]"
    if evict_first:
        return (
            "{.reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0; "
            "ld.global.L2::cache_hint." + args + ", policy;}"
        )
    return "ld.global." + args + ";"


class Codec:
    # Signs repeat every 128 elements. The low XOR stages implement
    # independent orthonormal transforms within that same physical layout.
    rotation_size = 128
    refine = False
    vector_signs = False
    zero_safe = False
    two_term = False
    vector_division = False
    paired_sums = False
    pair_butterfly = PairedFP32PreparationKernel.pair_butterfly

    @cute.jit
    def wide_rotate(self, values, signs, presigned: cutlass.Constexpr = False):
        n = self.vpl
        lane = cute.arch.lane_idx() % (128 // n)
        if cutlass.const_expr(not presigned):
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
        for level in cutlass.range_constexpr(
            self.rotation_size.bit_length() - n.bit_length()
        ):
            sign = (
                Int32(0x3F800000) | ((lane & (1 << level)) << (31 - level))
            ).bitcast(Float32)
            for j in cutlass.range_constexpr(n):
                values[j] = (
                    cute.arch.shuffle_sync_bfly(values[j], 1 << level)
                    + sign * values[j]
                )
        for j in cutlass.range_constexpr(n):
            values[j] *= Float32(self.rotation_size**-0.5)

    @cute.jit
    def wide_eden(
        self,
        values,
        signs,
        packed,
        tmp,
        start,
        rotate: cutlass.Constexpr = True,
        presigned: cutlass.Constexpr = False,
    ):
        n = self.vpl
        if cutlass.const_expr(rotate):
            self.wide_rotate(values, signs, presigned)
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
                if cutlass.const_expr(self.zero_safe):
                    # Unsigned decrement sends both signed zeros to UINT_MAX.
                    # Nonzero subnormals still force the division fallback.
                    low = Uint32(0x7FFFFFFF)
                    for l in cutlass.range_constexpr(size):
                        bits = values[base + l].bitcast(Int32) & 0x7FFFFFFF
                        low = cutlass.min(low, Uint32(bits) - Uint32(1))
                    safe = low >= Uint32((47 << 23) - 1)
                    divisor = denom
                else:
                    low = Int32(0x7FFFFFFF)
                    for l in cutlass.range_constexpr(size):
                        low = cutlass.min(
                            low, values[base + l].bitcast(Int32) & 0x7FFFFFFF
                        )
                    safe = low >= Int32(47 << 23)
                    divisor = scale
                if (
                    safe
                    & (divisor >= Float32(2.0**-64))
                    & (divisor <= Float32(2.0**32))
                ):
                    if cutlass.const_expr(self.two_term):
                        hi, lo = split_inverse(divisor)
                        if cutlass.const_expr(self.vector_division):
                            for l in cutlass.range_constexpr(size // 2):
                                idx = base + 2 * l
                                values[idx], values[idx + 1] = self.divide_pair(
                                    values[idx], values[idx + 1], hi, lo
                                )
                        else:
                            for l in cutlass.range_constexpr(size):
                                values[base + l] = divide(values[base + l], hi, lo)
                    else:
                        inv = Float32(1) / divisor
                        for l in cutlass.range_constexpr(size):
                            x = values[base + l]
                            if cutlass.const_expr(self.zero_safe):
                                # Subtract q*d-x from q in the correction. Reversing
                                # both signs preserves the original sign of -0 / d.
                                values[base + l] = nvvm.inline_ptx_hl(
                                    "{.reg .f32 q,r; mul.rn.f32 q, {$r0}, {$r1}; "
                                    "neg.f32 r, {$r0}; fma.rn.f32 r, q, {$r2}, r; "
                                    "neg.f32 r, r; fma.rn.f32 {$w0}, r, {$r1}, q;}",
                                    write_only_types=[Float32],
                                    read_only_args=[x, inv, divisor],
                                )
                            else:
                                values[base + l] = nvvm.inline_ptx_hl(
                                    "{.reg .f32 a,b; mul.rn.f32 a, {$r0}, {$r1}; fma.rn.f32 b, a, {$r2}, {$r0}; fma.rn.f32 {$w0}, b, {$r1}, a;}",
                                    write_only_types=[Float32],
                                    read_only_args=[x, inv, -divisor],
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
                            if cutlass.const_expr(self.paired_sums):
                                xx1, xy1 = self.grouped_pair_statistics(a, b, u, v)
                            else:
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
        for level in cutlass.range_constexpr(self.rotation_size.bit_length() - 3):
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
    def _gate_store(self, a, b, peak, q, s, at, h):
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
    def route_dot16(self, z, scales, projected, start, width, partial):
        sf = scales[self.scale_offset(start, width)].bitcast(Float8E4M3FN).to(
            Float32
        ) * Float32(0.0625)
        # Eight lanes per row. Each lane owns four of the original
        # four-value dot products and the entire E4M3 scale group.
        words = nvvm.inline_ptx_hl(
            "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[Uint32, Uint32],
            read_only_args=[z.iterator + start // 2],
        )
        dots = cute.make_rmem_tensor(4, Float32)
        for k in cutlass.range_constexpr(4):
            total = Float32(0)
            for j in cutlass.range_constexpr(2):
                bits = Int32(words[k // 2] >> ((k % 2) * 16 + j * 8))
                p, q = self._decode_native_pair(bits)
                total += projected[k * 4 + 2 * j] * (sf * p) + projected[
                    k * 4 + 2 * j + 1
                ] * (sf * q)
            for j in cutlass.range_constexpr(3):
                total += cute.arch.shuffle_sync_bfly(total, 4 >> j)
            dots[k] = total
        # Lanes perform XOR 16, 8 and 4 in the old indexing. Finish
        # XOR 2 then 1 locally, preserving the FP32 rounding tree.
        if start % 128 == 0:
            partial[start // 128] = (dots[0] + dots[2]) + (dots[1] + dots[3])

    @cute.jit
    def route_dot4(self, z, scales, projected, start, width, partial):
        # Decode four actual SiTU forward values per lane. One warp owns a
        # 128-channel partial dot. The SiTU outer scale is exactly 1/16.
        sf = scales[self.scale_offset(start, width)].bitcast(Float8E4M3FN).to(
            Float32
        ) * Float32(0.0625)
        total = Float32(0)
        for i in cutlass.range_constexpr(2):
            a, b = self._decode_native_pair(Int32(z[start // 2 + i]))
            total += projected[2 * i] * (sf * a) + projected[2 * i + 1] * (sf * b)
        for i in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, 16 >> i)
        if start % 128 == 0:
            partial[start // 128] = total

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
            values[j] *= Float32(self.rotation_size**-0.5)

    @cute.jit
    def eden(self, values, signs, packed, tmp, start, rotate: cutlass.Constexpr = True):
        # Correct the *chosen* direction before stochastic rounding. Scale-only
        # finalization is shared with the existing RTX E8M4 implementation.
        if cutlass.const_expr(rotate and self.rotation_size != 0):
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

    # A sparse block can cycle through more plans than the small factory
    # cache retains. Recreated operators must still hit the compiled cache,
    # including when nested inside JointPartners and ReusePack.
    def __hash__(self):
        return hash(self._compile_key)

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        return self._compile_key == other._compile_key

    def __init__(
        self,
        mode,
        rows=0,
        groups=0,
        cols=32,
        aligned=True,
        vpl=4,
        pack_scales=False,
        segment=0,
        panel=0,
        reverse=False,
        rotation_size=128,
        static_width=0,
        token_rows=0,
    ):
        # Preserve the original mode before stripping layout suffixes.
        self._compile_key = (
            mode,
            rows,
            groups,
            cols,
            aligned,
            vpl,
            pack_scales,
            segment,
            panel,
            reverse,
            rotation_size,
            static_width,
            token_rows,
        )
        self.token_rows = token_rows
        self.static_width = static_width
        self.rotation_size = rotation_size
        self.reverse = reverse
        self.panel = panel
        if vpl not in (4, 8, 16) or cols % vpl:
            raise ValueError("Invalid SiTU transpose layout")
        self.vpl = vpl
        self.segment = segment
        self.pack_scales = pack_scales
        self.cols = cols
        self.aligned = aligned
        self.observe = mode.endswith("_observe")
        mode = mode.removesuffix("_observe")
        self.gather_tokens = mode == "token_dw"
        # Use the same guarded reciprocal refinement and exact correction
        # order as wide_refine. Its paired stores need full 16-value groups.
        self.refine = self.gather_tokens and vpl == 16
        # A 128x32 dW tile has 256 independent 16-value quantizers.
        # Give each thread one on the token gather. The packed partner
        # benefits from retaining two quantizers and 128 threads.
        wide = segment > 0 and cols == 32 and vpl == 16
        self.threads = 256 if wide and self.gather_tokens else 128
        self.unroll_partner = wide and mode == "partner_z"
        self.weight_z = mode == "weighted_z"
        if self.gather_tokens:
            mode = "dw"
        if self.weight_z:
            mode = "partner_z"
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
        # A transposed RHT16 group has one sign per logical source row.
        # Sign the incoming eight values together, before the block exchange.
        self.signed_load = (
            segment > 0
            and rotation_size == 16
            and vpl == 16
            and (self.gather_tokens or self.mode == "partner_z")
        )

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        elems = 256 if cutlass.const_expr(self.mode in ("input", "down")) else 128
        if cutlass.const_expr(
            self.mode in ("partner", "partner_dw", "partner_z", "partner_down", "dw")
        ):
            elems = 32 * self.cols
        self.kernel(x, args, m, k).launch(
            grid=(m * k // (4 * elems) + self.extra, 1, 1),
            block=(self.threads, 1, 1),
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
                if cutlass.const_expr(self.segment > 0):
                    source = (
                        row // self.segment * self.segment
                        + row % self.segment // 2
                        + row % 2 * (self.segment // 2)
                    )
                else:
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
                    self.finish_scales(args, block)
                else:
                    self.transpose(x, args, m, k, block - self.extra)
            else:
                self.transpose(x, args, m, k, block)

    @cute.jit
    def finish_scales(self, args, block):
        tmp, maximum, uniforms, dst, factors = args[5:10]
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

    @cute.jit
    def scale_draws(self, uniforms, i):
        return nvvm.inline_ptx_hl(
            "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Float32, Float32, Float32, Float32],
            read_only_args=[uniforms.iterator + i],
        )

    @cute.jit
    def round_word(self, tmp, scale, uniforms, i):
        word = Int32(0)
        src = load_bf4(tmp, i)
        coins = self.scale_draws(uniforms, i)
        for j in cutlass.range_constexpr(4):
            val = cute.arch.fmin(src[j] / scale, Float32(448))
            exponent = cutlass.max(val.bitcast(Int32) >> 23, Int32(121))
            steps = val * ((Int32(257) - exponent) << 23).bitcast(Float32)
            whole = Int32(steps)
            code = (exponent - 121) * 8 + whole
            if coins[j] < steps - whole.to(Float32):
                code += 1
            word |= code << (8 * j)
        return word

    @cute.jit
    def round4(self, tmp, scale, uniforms, dst, idx):
        # Positive E4M3 codes have 8 points per binade above 2^-6.
        # Multiplying by the reciprocal power-of-two spacing puts adjacent
        # codes one unit apart, including the subnormal interval.
        for i in cutlass.range(
            idx * 4, self.rounder.rows * self.rounder.groups, self.extra * 512, unroll=1
        ):
            word = self.round_word(tmp, scale, uniforms, i)
            offset = i
            if cutlass.const_expr(self.rounder.config.layout == "mma128"):
                offset = self.scale_offset(i * 16, self.rounder.groups * 16)
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[dst.iterator + offset, word],
            )

    @cute.jit
    def transpose(self, x, args, m, k, block, space=None):
        # Send adjacent source rows to distinct banks on the write. Undo
        # the XOR on the transposed read before the paired butterfly.
        cols = self.cols
        # Only specialize the reduction stride. Retain dynamic token counts.
        if cutlass.const_expr(self.static_width > 0):
            k = Int32(self.static_width)
        steps = cols // 8
        bank_step = 64 // cols
        # Leave the first GEMM tiles hot by packing the first experts last.
        # Apply only to transpose CTAs, after subtracting the rounder grid.
        if cutlass.const_expr(self.reverse):
            block = m // 128 * (k // cols) - 1 - block
        row0, col0 = block // (k // cols) * 128, block % (k // cols) * cols
        # Transpose [E,R,K] into [E,K,R]. The RHT never spans experts.
        size, start_row = m, Int32(0)
        if cutlass.const_expr(self.segment > 0):
            size = Int32(self.segment)
            start_row = row0 // self.segment * self.segment
        tid = cute.arch.thread_idx()[0]
        layout = cute.make_layout((128, cols), stride=(cols + 1, 1))
        if cutlass.const_expr(space is None):
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(Float32, layout)
        else:
            scratch = cute.make_tensor(space.iterator, layout)
        for i in cutlass.range_constexpr(steps * 128 // self.threads):
            r, c = tid // steps + i * (self.threads // steps), tid % steps * 8
            source = row0 + r
            if cutlass.const_expr(self.interleaved):
                # Restore logical row order before the paired RHT, so the
                # random sign for each gate/up component stays unchanged.
                local = source - start_row
                source = start_row + (
                    2 * local if local < size // 2 else 2 * local - size + 1
                )
            if cutlass.const_expr(self.token_rows > 0):
                # Change only the global source. RHT rows and random signs
                # remain in their original expert-local slot order.
                token = args[-7][source]
                source = token if (token >= 0) & (token < self.token_rows) else Int32(0)
            offset = source * k + col0 + c
            sr = ((r // 4) ^ ((r % 4) * bank_step)) + r % 4 * 32
            if cutlass.const_expr(self.mode != "dw"):
                scales, outer, signs, q, s = args[:5]
                idx = offset // 16
                if cutlass.const_expr(self.mode in ("partner_z", "partner_down")):
                    idx = self.scale_offset(offset, k)
                factor = scales[idx].bitcast(Float8E4M3FN).to(Float32)
                if cutlass.const_expr(self.weight_z):
                    # Decode Z with the forward scale. Only the rotated,
                    # weighted partner uses the tighter backward outer.
                    factor *= Float32(0.0625) * args[10][source]
                else:
                    factor *= outer[0]
                if cutlass.const_expr(self.signed_load):  # noqa: SIM102
                    if signs[r] < Float32(0.5):
                        factor = -factor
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
                signs, q, tmp = args[:3]
                if cutlass.const_expr(self.gather_tokens):
                    # Read G in token order. The RHT still runs along the local
                    # expert capacity, with dummy and padded rows set to zero.
                    # Flip both BF16 sign bits. Dummy slots must also keep
                    # the sign of zero used by the original butterfly.
                    mask = Uint32(0)
                    if cutlass.const_expr(self.signed_load):  # noqa: SIM102
                        if signs[r] < Float32(0.5):
                            mask = Uint32(0x80008000)
                    token = args[3][source]
                    if token >= 0 and token < x.shape[0] // k:
                        bits = nvvm.inline_ptx_hl(
                            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                            write_only_types=[Uint32, Uint32, Uint32, Uint32],
                            read_only_args=[x.iterator + token * k + col0 + c],
                        )
                        for j in cutlass.range_constexpr(4):
                            bits_j = bits[j] ^ mask
                            scratch[sr, c + 2 * j] = Float32(
                                Uint16(bits_j).bitcast(BFloat16)
                            )
                            scratch[sr, c + 2 * j + 1] = Float32(
                                Uint16(bits_j >> 16).bitcast(BFloat16)
                            )
                    else:
                        for j in cutlass.range_constexpr(8):
                            scratch[sr, c + j] = (mask & Uint32(0x80000000)).bitcast(
                                Float32
                            )
                elif cutlass.const_expr(self.aligned):
                    for idx in cutlass.range_constexpr(2):
                        loaded = load_bf4(x, offset + 4 * idx)
                        for j in cutlass.range_constexpr(4):
                            scratch[sr, c + 4 * idx + j] = loaded[j]
                else:
                    for j in cutlass.range_constexpr(8):
                        scratch[sr, c + j] = x[offset + j].to(Float32)
        cute.arch.sync_threads()
        n = self.vpl
        for i in cutlass.range(
            0, cols * 128 // (self.threads * n), unroll=2 if self.unroll_partner else 1
        ):
            position = (i * self.threads + tid) * n
            dest, base = position // 128, position % 128
            start = start_row * k + (col0 + dest) * size + (row0 - start_row) + base
            if cutlass.const_expr(self.panel > 0):
                # Emit [panel, expert, column, 2H] directly. The 128-wide
                # scale blocks move with their rows, never across experts.
                col = col0 + dest
                start = (
                    (col // self.panel * m + start_row) * self.panel
                    + (col % self.panel) * size
                    + row0
                    - start_row
                    + base
                )
            values = cute.make_rmem_tensor(n, Float32)
            for j in cutlass.range_constexpr(n):
                values[j] = scratch[
                    ((base + j) // 4 ^ (bank_step * (j % 4))) + 32 * (j % 4), dest
                ]
            if cutlass.const_expr(self.mode == "dw"):
                if cutlass.const_expr(n == 4):
                    self.eden(values, signs, q, tmp, start)
                else:
                    self.wide_eden(
                        values, signs, q, tmp, start, presigned=self.signed_load
                    )
            else:
                if cutlass.const_expr(n == 4):
                    self.rotate(values, signs)
                    word, scale = self.encode46(values, outer[0] * Float32(32), False)
                    self.store4(q, start, word)
                else:
                    self.wide_rotate(values, signs, presigned=self.signed_load)
                    scale = self.wide_fit(values, outer[0] * Float32(32), q, start)
                if start % 16 == 0:
                    if cutlass.const_expr(self.mode in ("partner_dw", "partner_z")):
                        s[self.scale_offset(start, size)] = scale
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


@dataclass(frozen=True)
class JointPartners:
    """Two independent backward operand pairs on one grid after the peaks.

    Each CTA rounds one gradient's scales or transposes one partner.
    Operand-specific signs, outer factors and rounding draws stay separate.
    """

    first: Prepare
    second: Prepare
    m1: int
    k1: int
    m2: int
    k2: int

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        tiles1 = self.m1 * self.k1 // (128 * self.first.cols)
        tiles2 = self.m2 * self.k2 // (128 * self.second.cols)
        blocks = self.first.extra + self.second.extra + tiles1 + tiles2
        self.kernel(x, args, tiles1).launch(
            grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, tiles1: cutlass.Constexpr):
        # A weighted Z partner carries an extra route-weight buffer.
        n = 10 + int(self.first.weight_z) if cutlass.const_expr(self.first.joint) else 5
        a, y, b = args[:n], args[n], args[n + 1 :]
        block = cute.arch.block_idx()[0]
        # Only one branch runs in a CTA. Both transpose layouts can use
        # the same shared allocation, including their bank padding.
        cols = max(self.first.cols, self.second.cols)
        space = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((128, cols), stride=(cols + 1, 1))
        )
        rounds = self.first.extra + self.second.extra
        if block < self.first.extra:
            if cutlass.const_expr(self.first.joint):
                self.first.finish_scales(a, block)
        elif block < rounds:
            if cutlass.const_expr(self.second.joint):
                self.second.finish_scales(b, block - self.first.extra)
        elif block < rounds + tiles1:
            self.first.transpose(
                x, a, Int32(self.m1), Int32(self.k1), block - rounds, space
            )
        else:
            self.second.transpose(
                y, b, Int32(self.m2), Int32(self.k2), block - rounds - tiles1, space
            )


@lru_cache(maxsize=16)
def prepare(
    mode,
    rows=0,
    groups=0,
    cols=32,
    aligned=True,
    vpl=4,
    pack_scales=False,
    segment=0,
    panel=0,
    reverse=False,
    rotation_size=128,
    static_width=0,
    token_rows=0,
):
    return Prepare(
        mode,
        rows,
        groups,
        cols,
        aligned,
        vpl,
        pack_scales,
        segment,
        panel,
        reverse,
        rotation_size,
        static_width,
        token_rows,
    )


class Fused(NVFP4SiTUKernel, Codec):
    """One CTA owns both 128-wide reduction axes of a derivative tile."""

    wide_exchange = False

    def __init__(self, problem, config, mode, route_dot=False):
        self.route_dot = route_dot
        self.wide_route = mode == "adjoint_route16"
        self.route128 = self.wide_route and problem.n == 128
        if self.wide_route:
            mode = "adjoint_keep_v16_bank_refine"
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
    def emit(self, values, signs, packed, tmp, start, rotate: cutlass.Constexpr = True):
        if cutlass.const_expr(self.vpl == 4):
            self.eden(values, signs, packed, tmp, start, rotate)
            return Int32(0)
        else:
            return self.wide_eden(values, signs, packed, tmp, start, rotate)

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
    def route_column(self, row, col):
        # A route warp reads all 32 groups of four columns at one row.
        # Move the intra-group bits above the bank index. XOR a row key
        # into the bank so MMA lanes writing eight rows also spread out.
        if cutlass.const_expr(self.wide_route):
            return self.exchange_column(row, col)
        else:
            return ((col & 3) << 5) | ((col >> 2) ^ ((col & 2) << 3) ^ ((row & 7) << 1))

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
        self._gate_store(a, b, peak, q, s, at, h)

    @cute.jit
    def _segment(self, vec, expert, size):
        return cute.make_tensor(
            vec.iterator + expert * size, cute.make_layout((size,), stride=(1,))
        )

    @cute.jit
    def _route128(
        self,
        scratch,
        pre,
        equalizer,
        z,
        scale_z,
        partial,
        bm,
        tidx,
        sx,
        sw,
        out,
        tmpx,
        qw,
        tmpw,
    ):
        # The 16 MMA warps now own two rows per eight lanes. Keep each
        # projected value in the lane that computes its route contribution
        # and both derivatives. The row RHT can consume registers directly.
        up = cute.make_rmem_tensor(32, Float32)
        gate = cute.make_rmem_tensor(32, Float32)
        col = tidx % 8 * 16
        if tidx < 512:
            for i in cutlass.range_constexpr(2):
                r = i * 64 + tidx // 8
                row = bm * 128 + r
                vals = cute.make_rmem_tensor(16, Float32)
                for j in cutlass.range_constexpr(16):
                    vals[j] = scratch[r, self.exchange_column(r, col + j)]
                self.route_dot16(z, scale_z, vals, row * 128 + col, 128, partial)
                for j in cutlass.range_constexpr(4):
                    # Four BF16 pairs within one saved 8x8 block.
                    at = (
                        row // 8 * 1024
                        + (col + 4 * j) // 8 * 64
                        + row % 8 * 8
                        + 4 * j % 8
                    )
                    words = nvvm.inline_ptx_hl(
                        "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                        write_only_types=[Uint32] * 4,
                        read_only_args=[pre.iterator + at * 2],
                    )
                    for l in cutlass.range_constexpr(4):
                        g = Uint16(words[l]).bitcast(BFloat16).to(Float32)
                        u = Uint16(words[l] >> 16).bitcast(BFloat16).to(Float32)
                        _, dg, du = self._values(g, u)
                        gate[i * 16 + j * 4 + l] = (vals[j * 4 + l] * dg) * equalizer[
                            row
                        ]
                        up[i * 16 + j * 4 + l] = (vals[j * 4 + l] * du) * equalizer[row]
        cute.arch.sync_threads()
        # Reuse the projection tile for the two transposes in turn.
        for half in cutlass.range_constexpr(2):
            if tidx < 512:
                for i in cutlass.range_constexpr(2):
                    r = i * 64 + tidx // 8
                    a = cute.make_rmem_tensor(16, Float32)
                    if cutlass.const_expr(self.rotation_size == 16):
                        # Only the copy headed to dW gets the slot-axis sign.
                        scale_sign = Float32(1)
                        if sw[r] < Float32(0.5):
                            scale_sign = Float32(-1)
                    for j in cutlass.range_constexpr(16):
                        if cutlass.const_expr(half == 0):
                            a[j] = gate[i * 16 + j]
                        else:
                            a[j] = up[i * 16 + j]
                        scratch[r, self.exchange_column(r, col + j)] = (
                            a[j] * scale_sign
                            if cutlass.const_expr(self.rotation_size == 16)
                            else a[j]
                        )
                    self.emit(
                        a,
                        sx,
                        out,
                        tmpx,
                        (bm * 128 + r) * 256 + half * 128 + col,
                        not self.reuse_gate,
                    )
            cute.arch.sync_threads()
            if tidx < 512:
                for i in cutlass.range(0, 2, unroll=1):
                    r = i * 64 + tidx // 8
                    b = cute.make_rmem_tensor(16, Float32)
                    for j in cutlass.range_constexpr(16):
                        b[j] = scratch[col + j, self.exchange_column(col + j, r)]
                    self.wide_eden(
                        b,
                        sw,
                        qw,
                        tmpw,
                        (half * 128 + r) * self.problem.m + bm * 128 + col,
                        presigned=self.rotation_size == 16,
                    )
            cute.arch.sync_threads()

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
        # The grouped mainloop already rebases out and both MMA operands.
        # Auxiliary buffers still span all experts, including the transposed dW.
        if cutlass.const_expr(self.batch_count > 1):
            expert = cute.arch.block_idx()[2]
            m0, n0 = self.problem.m, self.problem.n
            equalizer = self._segment(equalizer, expert, m0)
        if cutlass.const_expr(self.mode == "gate"):
            q, s = aux[2], aux[3]
            if cutlass.const_expr(self.batch_count > 1):
                q = self._segment(q, expert, m0 * n0 // 4)
                s = self._segment(s, expert, m0 * n0 // 32)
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
                    if cutlass.const_expr(self.save_pre):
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
            if cutlass.const_expr(self.batch_count > 1):
                out = cute.make_tensor(
                    out.iterator, cute.make_layout((m * h,), stride=(1,))
                )
                pre = self._segment(pre, expert, m * h * 2)
                tmpx = self._segment(tmpx, expert, m * h // 8)
                qw = self._segment(qw, expert, m * h)
                tmpw = self._segment(tmpw, expert, m * h // 8)
            # Padding avoids 32-way column conflicts during the token rotation.
            scratch = storage.glu_scratch.get_tensor(
                cute.make_layout(
                    (128, 128), stride=(128 if self.xor_exchange else 129, 1)
                )
            )
            if cutlass.const_expr(self.route_dot):
                partial, z, scale_z = aux[8], aux[9], aux[10]
                if cutlass.const_expr(self.batch_count > 1):
                    partial = self._segment(partial, expert, m * h // 128)
                    z = self._segment(z, expert, m * h // 2)
                    scale_z = self._segment(scale_z, expert, m * h // 16)
                if tidx < workers:
                    for j in cutlass.range_constexpr(cute.size(acc)):
                        rr, cc = coords[j][0] - bm * 128, coords[j][1] - bn * 128
                        scratch[rr, self.route_column(rr, cc)] = acc[j] * factor
                cute.arch.sync_threads()
                if cutlass.const_expr(self.route128):
                    self._route128(
                        scratch,
                        pre,
                        equalizer,
                        z,
                        scale_z,
                        partial,
                        bm,
                        tidx,
                        sx,
                        sw,
                        out,
                        tmpx,
                        qw,
                        tmpw,
                    )
                elif tidx < workers:
                    if cutlass.const_expr(self.wide_route):
                        for i in cutlass.range_constexpr(1024 // workers):
                            rr, cc = (i * workers + tidx) // 8, tidx % 8 * 16
                            vals = cute.make_rmem_tensor(16, Float32)
                            for j in cutlass.range_constexpr(16):
                                vals[j] = scratch[rr, self.route_column(rr, cc + j)]
                            self.route_dot16(
                                z,
                                scale_z,
                                vals,
                                (bm * 128 + rr) * h + bn * 128 + cc,
                                h,
                                partial,
                            )
                    else:
                        for i in cutlass.range(0, 4096 // workers, unroll=1):
                            rr, cc = (i * workers + tidx) // 32, tidx % 32 * 4
                            vals = cute.make_rmem_tensor(4, Float32)
                            for j in cutlass.range_constexpr(4):
                                vals[j] = scratch[rr, self.route_column(rr, cc + j)]
                            self.route_dot4(
                                z,
                                scale_z,
                                vals,
                                (bm * 128 + rr) * h + bn * 128 + cc,
                                h,
                                partial,
                            )
                if cutlass.const_expr(not self.route128):
                    cute.arch.sync_threads()
            if cutlass.const_expr(not self.route128):
                self._emit_derivatives(
                    acc,
                    coords,
                    pre,
                    equalizer,
                    factor,
                    scratch,
                    bm,
                    bn,
                    tidx,
                    workers,
                    m,
                    h,
                    sx,
                    sw,
                    out,
                    tmpx,
                    qw,
                    tmpw,
                    aux,
                )
        else:
            if tidx < workers:
                for i in cutlass.range_constexpr(cute.size(acc)):
                    row, col = coords[i][0], coords[i][1]
                    out[row, col] = BFloat16(acc[i] * factor / equalizer[row])

    @cute.jit
    def _emit_derivatives(
        self,
        acc,
        coords,
        pre,
        equalizer,
        factor,
        scratch,
        bm,
        bn,
        tidx,
        workers: cutlass.Constexpr,
        m: cutlass.Constexpr,
        h: cutlass.Constexpr,
        sx,
        sw,
        out,
        tmpx,
        qw,
        tmpw,
        aux,
    ):
        peak_x, peak_w = Int32(0), Int32(0)
        for half in cutlass.range_constexpr(2):
            if tidx < workers:
                pairs = cute.make_rmem_tensor(cute.size(acc), Uint32)
                if cutlass.const_expr(not self.keep_derivative or half == 0):
                    for j in cutlass.range_constexpr(cute.size(acc) // 2):
                        rr, cc = coords[2 * j][0], coords[2 * j][1]
                        at = (rr // 8) * h * 8 + (cc // 8) * 64 + rr % 8 * 8 + cc % 8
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
                        not self.reuse_gate,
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


@cute.jit
def divide25(x):
    """FP32 SiTU up input divided by 25, including signed zero and infinity.

    Round the estimate q, then correct its residual 25q-x with an FMA.
    The residual sign keeps -0 on the negative zero input.
    """
    return nvvm.inline_ptx_hl(
        "{.reg .f32 q,r; mul.rn.f32 q, {$r0}, 0f3d23d70a; "
        "neg.f32 r, {$r0}; fma.rn.f32 r, q, 0f41c80000, r; "
        "fma.rn.f32 r, r, 0fbd23d70a, q; "
        ".reg .pred inf; testp.infinite.f32 inf, q; selp.f32 {$w0}, q, r, inf;}",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def sigmoid_reciprocal(x):
    """Correct a reciprocal estimate on [1, +inf] with one FP32 residual.

    Scale by 2^-16 so both the finite input and the estimate are normal
    even for the largest FP32 denominator. The rounded base b may be
    subnormal. Correct b with the original normal estimate multiplied
    by a scaled residual, retaining the precision lost in forming b.
    """
    return nvvm.inline_ptx_hl(
        "{.reg .f32 q,r,b; .reg .pred inf; "
        "mul.rn.f32 q, {$r0}, 0f37800000; "
        "rcp.approx.ftz.f32 q, q; "
        "mul.rn.f32 b, q, 0f37800000; "
        "neg.f32 r, b; fma.rn.f32 r, r, {$r0}, 0f3f800000; "
        "mul.rn.f32 r, r, 0f37800000; fma.rn.f32 r, r, q, b; "
        "testp.infinite.f32 inf, {$r0}; selp.f32 {$w0}, 0f00000000, r, inf;}",
        write_only_types=[Float32],
        read_only_args=[x],
    )


class FmaGate(Fused):
    """Forward-only SiTU epilogue with corrected FP32 divisions."""

    @cute.jit
    def _values(self, gate, up):
        scaled = divide25(up)
        t = self._tanh(gate * Float32(0.25))
        sigmoid = sigmoid_reciprocal(Float32(1) + cute.exp(-gate))
        v = self._tanh(scaled)
        # This path stores the same BF16 preactivations. The separate
        # adjoint computes both derivatives with its original arithmetic.
        return (t * sigmoid) * (Float32(100) * v), Float32(0), Float32(0)


class PairedSaveGate(Fused):
    """Write adjacent BF16 gate/up pairs together, retaining the 8x8 read layout."""

    stripe4 = True

    @cute.jit
    def gate_column(self, row, col):
        shift = 4 if cutlass.const_expr(self.stripe4) else 3
        return col ^ ((row & 7) << 2) ^ ((col >> shift) & 3)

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
        factors, eq, q, s = aux
        factor = factors[0] * factors[1]
        h = self.problem.n // 2
        if cutlass.const_expr(self.batch_count > 1):
            expert = cute.arch.block_idx()[2]
            m = self.problem.m
            eq = self._segment(eq, expert, m)
            q = self._segment(q, expert, m * h // 2)
            s = self._segment(s, expert, m * h // 16)
        scratch = storage.glu_scratch.get_tensor(
            cute.make_layout((128, 64), stride=(64, 1))
        )
        if tidx < 512:
            # Two N8 fragments give each lane a pair of words four columns apart.
            # Swap the inner words between even and odd lanes for 8-byte stores.
            for j in cutlass.range_constexpr(8):
                p = j // 2 * 8 + j % 2 * 2
                row, col = coords[p][0], coords[p][1] // 2
                scale = factor * eq[row]
                words = cute.make_rmem_tensor(2, Uint32)
                for z in cutlass.range_constexpr(2):
                    i = p + 4 * z
                    g, u = acc[i] * scale, acc[i + 1] * scale
                    words[z] = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[g, u],
                    )
                    value, _, _ = self._values(g, u)
                    r = row - bm * 128
                    c = coords[i][1] // 2 - bn * 64
                    scratch[r, self.gate_column(r, c)] = value
                x = words[1]
                if tidx % 2:
                    x = words[0]
                y = cute.arch.shuffle_sync_bfly(x, 1)
                if tidx % 2:
                    words[0] = y
                else:
                    words[1] = y
                at = (
                    row // 8 * h * 8
                    + col // 8 * 64
                    + row % 8 * 8
                    + col % 4 // 2 * 2
                    + tidx % 2 * 4
                )
                nvvm.inline_ptx_hl(
                    "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                    read_only_args=[out.iterator + at * 2, words[0], words[1]],
                )
        cute.arch.sync_threads()
        if tidx < 512:
            r, c = tidx // 4, tidx % 4 * 16
            self._gate_group(scratch, r, c, q, s, (bm * 128 + r) * h + bn * 64 + c, h)
        cute.arch.sync_threads()


class RegisterGate(Fused):
    """Each four-lane team owns four complete 1x16 scale groups."""

    def __init__(self, problem, config, mode, route_dot=False):
        if mode != "gate_register_row" or config.num_mma_warps != 16:
            raise ValueError("Register gate requires 16 MMA warps")
        super().__init__(problem, config, "gate_tma_row", route_dot)
        self.glu_scratch_elems = 0

    def _setup_static_layouts(self):
        super()._setup_static_layouts()
        # Keep the original TMA and packed B layouts. Exchange N bits 4
        # and 5 in the MMA mapping so the two warp columns cover adjacent
        # gate/up pairs within each quantization group. CuTe applies the
        # same permutation to scale reads and accumulator coordinates.
        self.tiled_mma = cute.make_tiled_mma(
            self._make_mma_op(),
            cute.make_layout((8, 2, 1)),
            permutation_mnk=(
                128,
                cute.make_layout((8, 2, 2, 2), stride=(1, 32, 8, 16)),
                64,
            ),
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
        factors, equalizer, q, s = aux
        factor = factors[0] * factors[1]
        h = self.problem.n // 2
        if cutlass.const_expr(self.batch_count > 1):
            e = cute.arch.block_idx()[2]
            m = self.problem.m
            equalizer = self._segment(equalizer, e, m)
            q = self._segment(q, e, m * h // 2)
            s = self._segment(s, e, m * h // 16)
        if tidx < 512:
            # A lane has four strided values from each of two rows
            # and two groups of columns. Keep all of them in FP32.
            vals = cute.make_rmem_tensor(16, Float32)
            for i in cutlass.range_constexpr(16):
                row, col = coords[2 * i][0], coords[2 * i][1] // 2
                scale = factor * equalizer[row]
                g, u = acc[2 * i] * scale, acc[2 * i + 1] * scale
                if cutlass.const_expr(self.save_pre):
                    at = (row // 8) * h * 8 + (col // 8) * 64 + row % 8 * 8 + col % 8
                    word = nvvm.inline_ptx_hl(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                        write_only_types=[Uint32],
                        read_only_args=[g, u],
                    )
                    nvvm.inline_ptx_hl(
                        "st.global.u32 [{$r0}], {$r1};",
                        read_only_args=[out.iterator + at * 2, word],
                    )
                z, _, _ = self._values(g, u)
                vals[(i // 8 * 2 + i % 2) * 4 + i // 2 % 4] = z
            # Transpose two group bits with the low lane bits.
            for p in cutlass.range_constexpr(2):
                bit = 1 << p
                for ix in cutlass.range_constexpr(16):
                    if cutlass.const_expr((ix // 4) & bit == 0):
                        v = vals[ix + bit * 4]
                        if (tidx & bit) != 0:
                            v = vals[ix]
                        v = cute.arch.shuffle_sync_bfly(v, bit)
                        if (tidx & bit) != 0:
                            vals[ix] = v
                        else:
                            vals[ix + bit * 4] = v
            r = coords[0][0] + 8 * (tidx % 2)
            c = coords[0][1] // 2
            at = r * h + (c & ~15) + (tidx // 2 % 2) * 32
            self._quant(vals, q, s, at, h)

    @cute.jit
    def _quant(self, vals, q, s, at, h):
        a = cute.make_rmem_tensor(8, Float32)
        b = cute.make_rmem_tensor(8, Float32)
        peak = Int32(0)
        for j in cutlass.range_constexpr(8):
            a[j] = vals[j % 4 * 4 + j // 4]
            b[j] = vals[j % 4 * 4 + j // 4 + 2]
            peak = cutlass.max(peak, a[j].bitcast(Int32) & 0x7FFFFFFF)
            peak = cutlass.max(peak, b[j].bitcast(Int32) & 0x7FFFFFFF)
        self._gate_store(a, b, peak, q, s, at, h)


def schedule(mode, warps=8):
    small = mode.startswith("adjoint")
    wide_route = mode == "adjoint_route16"
    native = mode in ("gate_tma_row", "gate_fma_row", "gate_register_row")
    staged = mode == "gate_staged_row"
    swizzle = "32b" if small else "64b"
    return NVFP4GemmConfig(
        tile_k=64 if small else 128,
        stages=3 if native else 2,
        scale_role="tma" if native else "consumers",
        scale_layout="mma128" if native else "row_major",
        k_tile_unroll=4 if staged or native else 1,
        scale_recycle="staged" if staged or wide_route else "barrier",
        a_ldmatrix_matrices=2 if wide_route else 4,
        b_ldmatrix_matrices=2 if wide_route else 4,
        atom_layout_m=warps // 2,
        epilogue="direct",
        store_vec=1,
        a_swizzle=swizzle,
        b_swizzle=swizzle,
    )


@lru_cache(maxsize=96)
def compile_fused(
    m,
    n,
    k,
    mode,
    warps,
    experts=1,
    route_dot=False,
    rotation_size=128,
    reuse_gate=False,
    save_pre=True,
):
    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def vector(t, size):
        return cute.runtime.make_fake_tensor(t, (size,), stride=(1,), assumed_align=4)

    from .nvfp4_gemm import _fake_nvfp4_scales

    from ._expert_cache import compile_static

    # Gate aliases below share a lowered mode but select different implementations.
    signature = (
        "situ_fused", m, n, k, mode, warps, experts, route_dot, rotation_size,
        reuse_gate, save_pre,
    )
    corrected = mode == "adjoint_wide_corrected"
    if corrected:
        mode = "adjoint_keep_v16_bank_refine"
    paired_save = mode == "gate_pairs_row"
    if paired_save:
        if warps != 16:
            raise ValueError("Paired gate saves require 16 MMA warps")
        # Without training saves, keep the TMA gate.
        mode = "gate_tma_row"
    cfg = schedule(mode, warps)
    p = NVFP4Problem(m, n, k)
    error = cfg.rejection(p)
    if error:
        raise ValueError(error)
    impl = RegisterGate if mode == "gate_register_row" else Fused
    if corrected:
        from .situ_eden_adjoint import CorrectedFused

        impl = CorrectedFused
    if paired_save and save_pre:
        impl = PairedSaveGate
    if mode == "gate_fma_row":
        if warps != 16:
            raise ValueError("FMA gate requires 16 MMA warps")
        impl, mode = FmaGate, "gate_tma_row"
    kernel = impl(p, cfg, mode, route_dot)
    kernel.rotation_size = rotation_size
    kernel.reuse_gate = reuse_gate
    kernel.save_pre = save_pre
    kernel.batch_count = experts
    kernel.batch_output_shape = (m, n)
    m *= experts
    args = (vector(Float32, 2), vector(Float32, m))
    out = matrix(BFloat16, m, n) if save_pre else matrix(BFloat16, 1, 8)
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
    if route_dot:
        args += (
            vector(Float32, m * n // 128),
            vector(Uint8, m * n // 2),
            vector(Uint8, m * n // 16),
        )
    if mode.endswith("_max"):
        args += (
            vector(Float32, m * n // 16384 * warps),
            vector(Float32, m * n // 16384 * warps),
        )
    return compile_static(
        signature,
        kernel,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, experts * n, k),
        _fake_nvfp4_scales(m, k, cfg),
        _fake_nvfp4_scales(experts * n, k, cfg),
        out,
        args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        capacity_default=True,
        options="--enable-tvm-ffi --opt-level 3",
    )


@dataclass(frozen=True)
class CastRow(Codec):
    # The CuTe launch cache keys on the operator. Reuse it across layers.
    rotation_size: int = 128

    @cute.jit
    def __call__(self, g, args, m: Int32, k: Int32, stream):
        self.kernel(g, args).launch(
            grid=(m * k // 512, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, g, args):
        signs, copy, q, tmp = args
        start = cute.arch.block_idx()[0] * 512 + cute.arch.thread_idx()[0] * 4
        loaded = nvvm.inline_ptx_hl(
            "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Float32, Float32, Float32, Float32],
            read_only_args=[g.iterator + start],
        )
        values = cute.make_rmem_tensor(4, Float32)
        words = cute.make_rmem_tensor(2, Uint32)
        for i in cutlass.range_constexpr(2):
            lo = BFloat16(loaded[2 * i])
            hi = BFloat16(loaded[2 * i + 1])
            words[i] = Uint32(lo.bitcast(Uint16)) | (Uint32(hi.bitcast(Uint16)) << 16)
            values[2 * i] = Float32(lo)
            values[2 * i + 1] = Float32(hi)
        nvvm.inline_ptx_hl(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[copy.iterator + start, words[0], words[1]],
        )
        self.eden(values, signs, q, tmp, start)
