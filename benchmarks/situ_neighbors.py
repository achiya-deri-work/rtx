"""Six scale candidates in the fixed-outer E128 forward, ordinary stochastic adjoint."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float8E4M3FN, Float32, Int32, Uint8, cute
from torch import Tensor

from rtx import experimental_direct_projection as direct
from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_projection import PairPack
from rtx.kernels.mxfp8_saved import launch


@dataclass(frozen=True)
class NeighborPack(PairPack):
    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        s6 = self._e4m3_scale(peak / (Float32(6) * outer)).bitcast(Uint8)
        s4 = self._e4m3_scale(peak / (Float32(4) * outer)).bitcast(Uint8)
        # Evaluate ordinary /6 and /4 first. Strict improvement preserves ties.
        code = s6
        loss, word = self._candidate(
            values, code.bitcast(Float8E4M3FN).to(Float32) * outer, False
        )
        for i in cutlass.range_constexpr(5):
            other = s4
            if cutlass.const_expr(i > 0):
                center = s6 if cutlass.const_expr(i <= 2) else s4
                shift = -1 if cutlass.const_expr(i % 2 == 1) else 1
                other = Uint8(
                    cutlass.min(
                        Int32(126), cutlass.max(Int32(8), Int32(center) + shift)
                    )
                )
            alt, bits = self._candidate(
                values, other.bitcast(Float8E4M3FN).to(Float32) * outer, False
            )
            if alt < loss:
                code, loss, word = other, alt, bits
        return word, code


@torch.library.custom_op(
    "rtx_experimental::situ_neighbor_pack", mutates_args=(), device_types="cuda"
)
def encode(x: Tensor, w: Tensor) -> list[Tensor]:
    _check_sm12x(x.device)
    m, d = x.shape
    n = w.shape[0]
    direct._aligned(m, n, d)
    direct._check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
    )
    with torch.cuda.device(x.device):
        x, w = (p if p.data_ptr() % 16 == 0 else p.clone() for p in (x, w))
        out = fake(x, w)
        launch(NeighborPack(d, True), m, n, x, w, out[-1], *out[:4])
        return out


@encode.register_fake
def fake(x, w):
    return _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)


class OutputProjection(direct._Direct):
    @staticmethod
    def forward(ctx, x, w, prepack, fwd, dx, dw, parallel):
        if prepack or fwd == "k256_split":
            raise ValueError("Expected direct 32K output projection")
        ctx.parallel = parallel
        ctx.dx, ctx.dw, ctx.prepack = dx, dw, False
        ctx.save_for_backward(x, w)
        qx, sx, qw, sw, factor = encode(x, w)
        return direct._gemm(qx, qw, sx, sw, factor, fwd)
