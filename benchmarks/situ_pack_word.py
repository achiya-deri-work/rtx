"""Compare packing a full word before decoding it for FP32 grid selection."""

import cutlass
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_square_weights import StreamingSquareWeights

from .probe_situ_scale_pair import Pair


class Word:
    @cute.jit
    def _local_candidate(self, values, factor):
        inv = Float32(1) / factor
        scaled = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(8):
            scaled[j] = values[j] * inv
        word, w0, w1, w2, w3 = nvvm.inline_ptx_hl(
            "{.reg .b8 a,b,c,d; "
            "cvt.rn.satfinite.e2m1x2.f32 a, {$r1}, {$r0}; "
            "cvt.rn.satfinite.e2m1x2.f32 b, {$r3}, {$r2}; "
            "cvt.rn.satfinite.e2m1x2.f32 c, {$r5}, {$r4}; "
            "cvt.rn.satfinite.e2m1x2.f32 d, {$r7}, {$r6}; "
            "mov.b32 {$w0}, {a,b,c,d}; "
            "cvt.rn.bf16x2.e2m1x2 {$w1}, a; cvt.rn.bf16x2.e2m1x2 {$w2}, b; "
            "cvt.rn.bf16x2.e2m1x2 {$w3}, c; cvt.rn.bf16x2.e2m1x2 {$w4}, d;}",
            write_only_types=[Int32, Uint32, Uint32, Uint32, Uint32],
            read_only_args=[scaled[i] for i in range(8)],
        )
        loss = Float32(0)
        for j in cutlass.range_constexpr(4):
            bits = (w0, w1, w2, w3)[j]
            da = values[2 * j] - (bits << 16).bitcast(Float32) * factor
            db = (
                values[2 * j + 1]
                - (bits & Uint32(0xFFFF0000)).bitcast(Float32) * factor
            )
            loss += da * da + db * db
        return loss, word


class Bank(StreamingSquareWeights):
    _local_candidate = Word._local_candidate


class Scatter(WarpScatter):
    _local_candidate = Word._local_candidate


class PairBank(Bank):
    encode46 = Pair.encode46


class PairScatter(Scatter):
    encode46 = Pair.encode46
