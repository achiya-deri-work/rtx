"""Test adjacent E4M3 scale codes while retaining the direct stochastic backward."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, Uint8, cute

from rtx.experimental_direct_projection import _gemm
from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.experimental_situ_eden import _aligned, _check_buffers
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_projection import HandoffPack
from rtx.kernels.mxfp8_saved import launch

from .direct_scale_probe import Probe


@dataclass(frozen=True)
class Neighbor(HandoffPack):
    trigger = False
    radius: int = 1

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        s6 = self._e4m3_scale(peak * (Float32(1 / 6) / outer))
        s4 = self._e4m3_scale(peak * (Float32(1 / 4) / outer))
        c6 = Int32(s6.bitcast(Uint8))
        c4 = Int32(s4.bitcast(Uint8))
        off = outer.bitcast(Int32) - Int32(7 << 23)
        best, word = self._candidate(values, (off + (c6 << 20)).bitcast(Float32), False)
        scale = c6
        for j in cutlass.range_constexpr(1, 2 + 4 * self.radius):
            code = c6
            if cutlass.const_expr(j % 2 == 1):
                code = c4
            if cutlass.const_expr(j >= 2):
                step = (j + 2) // 4
                if cutlass.const_expr(j % 4 >= 2):
                    code = cutlass.max(code - step, Int32(8))
                else:
                    code = cutlass.min(code + step, Int32(126))
            err, alt = self._candidate(
                values, (off + (code << 20)).bitcast(Float32), False
            )
            if err < best:
                best, scale, word = err, code, alt
        return word, Uint8(scale)


@torch.library.custom_op(
    "rtx_probe::projection_neighbor", mutates_args=(), device_types="cuda"
)
def pack(x: torch.Tensor, w: torch.Tensor, radius: int) -> list[torch.Tensor]:
    m, n = x.shape[0], w.shape[0]
    _aligned(m, n, 512)
    _check_sm12x(x.device)
    if n not in (512, 1536) or radius not in (0, 1, 2):
        raise ValueError("D512 QKV/O only")
    _check_buffers(
        x.device, [x, w], [((m, 512), torch.bfloat16), ((n, 512), torch.bfloat16)]
    )
    x, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, w))
    out = fake(x, w, radius)
    launch(Neighbor(512, True, radius), m, n, x, w, out[-1], *out[:4])
    return out


@pack.register_fake
def fake(x, w, radius):
    return _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, radius):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        qx, sx, qw, sw, f = pack(x, w, radius)
        return _gemm(
            qx, qw, sx, sw, f, "plain" if w.shape[0] == 512 else "projection_wide"
        )

    @staticmethod
    def backward(ctx, g):
        dx, dw, *_ = Probe.backward(ctx, g)
        return dx, dw, None


def project(x, w, mode):
    radius = {"control": 0, "near1": 1, "near2": 2}[mode]
    return Projection.apply(x.view(-1, 512), w, radius).view(*x.shape[:-1], w.shape[0])
