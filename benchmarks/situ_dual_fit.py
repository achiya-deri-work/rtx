"""Exact square 4/6 weight fits with alternate lane responsibilities."""

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_square_weights import StreamingSquareWeights


class Broadcast(StreamingSquareWeights):
    @cute.jit
    def score(self, values, inv, factor):
        loss = Float32(0)
        word = Int32(0)
        for j in cutlass.range_constexpr(4):
            a, b = values[2 * j], values[2 * j + 1]
            pair = Int32(self._quantize_pair(a * inv, b * inv))
            word |= (pair & 255) << (8 * j)
            u, v = self._decode_native_pair(pair)
            da, db = a - u * factor, b - v * factor
            loss += da * da + db * db
        return loss, word

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, True)
        lane = cute.arch.lane_idx()
        divisor = Float32(6) if lane % 2 == 0 else Float32(4)
        sf = self._e4m3_scale(peak / (divisor * outer))
        factor = sf.to(Float32) * outer
        inv = Float32(1) / factor
        code = Int32(sf.bitcast(Uint8))
        a, left = self.score(
            values, cute.arch.shuffle_sync(inv, 0), cute.arch.shuffle_sync(factor, 0)
        )
        b, right = self.score(
            values, cute.arch.shuffle_sync(inv, 1), cute.arch.shuffle_sync(factor, 1)
        )
        for j in cutlass.range_constexpr(5):
            a += cute.arch.shuffle_sync_bfly(a, 1 << j)
            b += cute.arch.shuffle_sync_bfly(b, 1 << j)
        source = Int32(1) if b < a else Int32(0)
        result = cute.arch.shuffle_sync(code, source)
        return (right if b < a else left), Uint8(result)


class Adjacent(Broadcast):
    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, True)
        lane = cute.arch.lane_idx()
        divisor = Float32(6) if lane % 2 == 0 else Float32(4)
        sf = self._e4m3_scale(peak / (divisor * outer))
        factor = sf.to(Float32) * outer
        inv = Float32(1) / factor
        code = Int32(sf.bitcast(Uint8))
        other = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            bits = (values[2 * j].bitcast(Uint32) >> 16) | (
                values[2 * j + 1].bitcast(Uint32) & Uint32(0xFFFF0000)
            )
            adjacent = cute.arch.shuffle_sync_bfly(bits, 1)
            other[2 * j] = Float32(Uint16(adjacent).bitcast(BFloat16))
            other[2 * j + 1] = Float32(Uint16(adjacent >> 16).bitcast(BFloat16))
        a, word = self.score(values, inv, factor)
        b, partner = self.score(other, inv, factor)
        loss = a + b
        for j in cutlass.range_constexpr(4):
            loss += cute.arch.shuffle_sync_bfly(loss, 2 << j)
        alt = cute.arch.shuffle_sync_bfly(loss, 1)
        alt_code = cute.arch.shuffle_sync_bfly(code, 1)
        alt_word = cute.arch.shuffle_sync_bfly(partner, 1)
        if (alt < loss) | ((alt == loss) & (lane % 2 == 1)):
            code, word = alt_code, alt_word
        return word, Uint8(code)


class Paired(Broadcast):
    vector_mul = True

    @cute.jit
    def score(self, values, inv, factor):
        loss = Float32(0)
        word = Int32(0)
        for j in cutlass.range_constexpr(4):
            a, b = values[2 * j], values[2 * j + 1]
            if cutlass.const_expr(self.vector_mul):
                x, y = nvvm.inline_ptx_hl(
                    "{.reg .b64 p,q; mov.b64 p, {{$r0}, {$r1}}; mov.b64 q, {{$r2}, {$r2}}; "
                    "mul.rn.f32x2 p,p,q; mov.b64 {{$w0}, {$w1}}, p;}",
                    write_only_types=[Float32, Float32],
                    read_only_args=[a, b, inv],
                )
            else:
                x, y = a * inv, b * inv
            pair = Int32(self._quantize_pair(x, y))
            word |= (pair & 255) << (8 * j)
            u, v = self._decode_native_pair(pair)
            da, db = nvvm.inline_ptx_hl(
                "{.reg .b64 xy,uv,f; mov.b64 xy, {{$r0}, {$r1}}; mov.b64 uv, {{$r2}, {$r3}}; "
                "mov.b64 f, {{$r4}, {$r4}}; mul.rn.f32x2 uv,uv,f; sub.rn.f32x2 xy,xy,uv; "
                "mov.b64 {{$w0}, {$w1}}, xy;}",
                write_only_types=[Float32, Float32],
                read_only_args=[a, b, u, v, factor],
            )
            loss += da * da + db * db
        return loss, word


class Scalar(Paired):
    vector_mul = False


class Strict(Adjacent):
    score = Scalar.score
    vector_mul = False


METHODS = {
    "broadcast": Broadcast,
    "adjacent": Adjacent,
    "paired": Paired,
    "scalar": Scalar,
    "strict": Strict,
}


class ReuseDivision(WarpScatter):
    """Share the reciprocal refinement used by sm_120a div.rn across a lane."""

    @cute.jit
    def equalized(self, words, eq):
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Float32(Uint16(words[j]).bitcast(BFloat16))
            values[2 * j + 1] = Float32(Uint16(words[j] >> 16).bitcast(BFloat16))
        # Row equalization is clamped to [2^-6, 2^6] for this recipe.
        # Use the ordinary instructions for lanes containing extreme values.
        extreme = Int32(0)
        for j in cutlass.range_constexpr(8):
            mag = values[j].bitcast(Int32) & 0x7FFFFFFF
            if (mag < 0x10000000) | (mag > 0x70000000):
                extreme = Int32(1)
        if extreme == 0:
            recip = nvvm.inline_ptx_hl(
                "{.reg .f32 r,t; rcp.approx.f32 r, {$r0}; "
                "neg.f32 t, {$r0}; fma.rn.f32 t, t, r, 0f3f800000; fma.rn.f32 {$w0}, t, r, r;}",
                write_only_types=[Float32],
                read_only_args=[eq],
            )
            for j in cutlass.range_constexpr(8):
                values[j] = nvvm.inline_ptx_hl(
                    "{.reg .f32 q,r; mul.rn.f32 q, {$r0}, {$r1}; "
                    "neg.f32 r, {$r2}; fma.rn.f32 r, r, q, {$r0}; fma.rn.f32 {$w0}, {$r1}, r, q;}",
                    write_only_types=[Float32],
                    read_only_args=[values[j], recip, eq],
                )
        else:
            for j in cutlass.range_constexpr(8):
                values[j] = values[j] / eq
        return values


SCATTER = {
    "reuse": ReuseDivision,
    "joint": ReuseDivision,
    "reuse_scalar": ReuseDivision,
}
METHODS.update(reuse=StreamingSquareWeights, joint=Paired, reuse_scalar=Scalar)
