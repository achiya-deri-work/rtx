"""Two-choice MS-EDEN for direct projection input gradients.

Choose the better aligned FP4 direction among the 6 and 4 fits for each
16-channel block. Keep the token-axis dW encoding and both scale reducers.
"""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .eden_dual_gradient import DualGradient, GuardedDualGradient


class _Pair(DualGradient):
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
        peak = Int32(0)
        for i in cutlass.range_constexpr(16):
            peak = cutlass.max(peak, values[i].bitcast(Int32) & 0x7FFFFFFF)
        # Rescale into [-1,1]. The zero block uses an exact zero corrected scale.
        top = peak.bitcast(Float32)
        inv = Float32(1) / cute.arch.fmax(top, Float32(2.0**-120))
        xx = Float32(0)
        for i in cutlass.range_constexpr(16):
            values[i] *= inv
            xx += values[i] * values[i]
        dot, norm = Float32(0), Float32(0)
        low, high = Int32(0), Int32(0)
        for t in cutlass.range_constexpr(2):
            divisor = Float32((6.0, 4.0)[t])
            xy, yy = Float32(0), Float32(0)
            payload = cute.make_rmem_tensor(2, Int32)
            for j in cutlass.range_constexpr(2):
                word = Int32(0)
                for p in cutlass.range_constexpr(4):
                    i = 8 * j + 2 * p
                    a, b = values[i], values[i + 1]
                    pair = Int32(self._quantize_pair(a * divisor, b * divisor))
                    word |= (pair & 255) << (8 * p)
                    u, v = self._decode_native_pair(pair)
                    xy += a * u + b * v
                    yy += u * u + v * v
                payload[j] = word
            if cutlass.const_expr(t == 0) or xy * xy * norm > dot * dot * yy:
                low, high, dot, norm = payload[0], payload[1], xy, yy
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[packed.iterator + start // 2, low, high],
        )
        corrected = Float32(0)
        if dot > Float32(0):
            corrected = top * (xx / dot)
        result = BFloat16(corrected)
        tmp[start // 16] = result
        return result.to(Float32).bitcast(Int32)


@dataclass(frozen=True)
class InputGradient(DualGradient):
    # One 32 x 128 CTA covers exactly one region of contiguous Q, K or V
    # channels. Zero is an ordinary O projection with no excluded channels.
    head_tiles: int = 0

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
        if cutlass.const_expr(self.zero_safe):
            basic = GuardedDualGradient(True, False)
        else:
            basic = DualGradient(True, False)
        pair = _Pair(True, False)
        result = Int32(0)
        # The second call in DualGradient is the token reduction for dW.
        if cutlass.const_expr(presigned):
            result = basic.wide_eden(values, signs, packed, tmp, start, False, True)
        elif cutlass.const_expr(self.head_tiles == 0):
            result = pair.wide_eden(values, signs, packed, tmp, start, False, False)
        else:
            if cute.arch.block_idx()[0] % (3 * self.head_tiles) < 2 * self.head_tiles:
                result = pair.wide_eden(values, signs, packed, tmp, start, False, False)
            else:
                result = basic.wide_eden(
                    values, signs, packed, tmp, start, False, False
                )
        return result
