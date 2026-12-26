"""Benchmark-only directions for the two SiTU gradient producers.

These classes specialize only the 16 values already in one thread's registers.
The standard scale reduction, RHT signs, packed partners and GEMMs stay fixed.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from unittest.mock import patch

import cutlass
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels import eden_dual_gradient as dual
from rtx.kernels import situ_eden_adjoint as adj

GRIDS = {
    "nn": (),
    "six": (6.0,),
    "four": (4.0,),
    "clip": (6.75,),
    "pair": (6.0, 4.0),
    "shift": (6.5, 4.25),
    "three": (6.0, 4.0, 5.25),
}


class Angle:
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
        if cutlass.const_expr(rotate):
            self.wide_rotate(values, signs, presigned)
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
        for t in cutlass.range_constexpr(len(self.grid)):
            divisor = Float32(self.grid[t])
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
                    if cutlass.const_expr(len(self.grid) > 1):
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
class Dual(Angle, dual.DualGradient):
    grid: tuple = (6.0,)


@dataclass(frozen=True)
class Derivative(Angle, adj.Derivative):
    grid: tuple = (6.0,)

    def __post_init__(self):
        super().__post_init__()
        if (
            self.direction != "paired"
            or self.vpl != 16
            or self.rotation_size != 16
            or self.reuse_gate
            or not self.rotate_dw
        ):
            raise ValueError("Expected the dense paired RHT16 derivative")


@contextmanager
def use(mode):
    """Only inside a single-process experiment, through capture of its graph."""
    grid = GRIDS[mode]
    if not grid:
        yield
        return
    with (
        patch.object(dual, "DualGradient", partial(Dual, grid=grid)),
        patch.object(adj, "Derivative", partial(Derivative, grid=grid)),
    ):
        yield
