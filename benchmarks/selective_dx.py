"""Selective QK and O gradient packing for the direct projection benchmark."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
from cutlass import Int32, cute

from rtx import experimental_direct_projection as direct
from rtx.kernels import eden_dual_gradient as dual

from . import situ_angle

Native = dual.DualGradient
PAIR = (6.0, 4.0)


@dataclass(frozen=True)
class InputOnly(Native):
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
        basic = Native(True, False)
        pair = situ_angle.Dual(True, False, grid=PAIR)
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


def producer(width, n):
    if width <= 0 or width % 128 or n not in (width, 3 * width):
        raise ValueError((width, n))
    return InputOnly(True, False, 0 if n == width else width // 128)


@contextmanager
def specialize(width):
    seen = Counter()
    original = direct._axes_impl

    def axes(y, u, sources, *, seeded=False):
        if not seeded or y.ndim != 2 or len(sources) not in (0, 2):
            raise ValueError((y.shape, len(sources), seeded))
        n = y.shape[1]
        op = producer(width, n)

        def bind(partials, rotated):
            if not partials or rotated:
                raise ValueError("Expected an unrotated projection with partial maxima")
            seen["qkv" if n != width else "o"] += 1
            seen["fresh" if sources else "prepared"] += 1
            return op

        with patch.object(dual, "DualGradient", bind):
            return original(y, u, sources, seeded=seeded)

    with patch.object(direct, "_axes_impl", axes):
        yield seen
