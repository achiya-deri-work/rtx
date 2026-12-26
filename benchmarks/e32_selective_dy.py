"""Benchmark-only per-projection and per-derivative choices for NVFP4 dY."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
from cutlass import Int32, cute

from rtx import experimental_direct_projection as direct
from rtx.kernels import eden_dual_gradient as dual

from . import situ_angle

BASE = ("mx", "nv", "dy")
NEW = ("o", "qk", "qko", "qko_dx", "qko_dw", "qko_three")
KEYS = (*BASE, *NEW)
PAIR = (6.0, 4.0)
THREE = (*PAIR, 5.25)


@dataclass(frozen=True)
class Group(dual.DualGradient):
    qkv: bool = False
    dx: bool = True
    dw: bool = True
    grid: tuple = PAIR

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
        # The 32x128 CTA spans a single Q, K or V region. Channel position in the
        # original dY tile is unchanged by the local transpose. The second
        # call in DualGradient sets presigned even in the unrotated variant.
        basic = Standard(True, False)
        pair = situ_angle.Dual(True, False, grid=self.grid)
        result = Int32(0)
        if cutlass.const_expr(self.dw if presigned else self.dx):
            if cutlass.const_expr(self.qkv):
                if cute.arch.block_idx()[0] % 12 < 8:
                    result = pair.wide_eden(
                        values, signs, packed, tmp, start, False, presigned
                    )
                else:
                    result = basic.wide_eden(
                        values, signs, packed, tmp, start, False, presigned
                    )
            else:
                result = pair.wide_eden(
                    values, signs, packed, tmp, start, False, presigned
                )
        else:
            result = basic.wide_eden(
                values, signs, packed, tmp, start, False, presigned
            )
        return result


Standard = dual.DualGradient


def producer(key, n):
    if n not in (512, 1536) or key not in (*NEW, "nv", "dy"):
        raise ValueError((key, n))
    qkv = n == 1536
    if key == "nv" or (key == "o" and qkv) or (key == "qk" and not qkv):
        return Standard(True, False)
    if key == "dy":
        return situ_angle.Dual(True, False, grid=PAIR)
    return Group(
        True,
        False,
        qkv,
        key != "qko_dw",
        key != "qko_dx",
        THREE if key == "qko_three" else PAIR,
    )


@contextmanager
def specialize(key):
    counts = Counter()
    original = direct._axes_impl

    def axes(y, u, sources, *, seeded=False):
        if not seeded or tuple(y.shape) not in ((8192, 512), (8192, 1536)):
            raise ValueError((y.shape, seeded))
        n = y.shape[1]

        def bind(partials, rotated):
            assert partials and not rotated
            counts["qkv" if n == 1536 else "o"] += 1
            return producer(key, n)

        with patch.object(dual, "DualGradient", bind):
            return original(y, u, sources, seeded=seeded)

    with patch.object(direct, "_axes_impl", axes):
        yield counts
