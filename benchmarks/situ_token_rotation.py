"""D512 experiment. Vary only the common token transform on both SiTU dW operands."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
from cutlass import Float32, cute

from rtx.kernels import eden_dual_gradient as dual
from rtx.kernels import situ_eden_adjoint as adj
from rtx.kernels import situ_partner_tile as tile
from rtx.kernels.situ_e32 import Seeded
from rtx.kernels.situ_eden import Codec, Prepare

SPANS = (1, 2, 4, 8, 16)


class Token:
    _default = Codec.wide_rotate

    @cute.jit
    def wide_rotate(self, values, signs, presigned: cutlass.Constexpr = False):
        # The three producers below always sign the transposed dW copy on load.
        # The original dX copy is signed inside the production rotation.
        if cutlass.const_expr(not presigned or self.span == 16):
            self._default(values, signs, presigned)
        else:
            for level in cutlass.range_constexpr(self.span.bit_length() - 1):
                step = 1 << level
                for pair in cutlass.range_constexpr(8):
                    lo = pair // step * (step * 2) + pair % step
                    hi = lo + step
                    a, b = values[lo], values[hi]
                    values[lo], values[hi] = a + b, a - b
            for j in cutlass.range_constexpr(16):
                values[j] *= Float32(self.span**-0.5)


@dataclass(frozen=True)
class Dual(Token, dual.DualGradient):
    span: int = 16


@dataclass(frozen=True)
class Derivative(Token, adj.Derivative):
    span: int = 16

    def __post_init__(self):
        super().__post_init__()
        if (
            self.direction != "paired"
            or self.vpl != 16
            or self.rotation_size != 16
            or self.reuse_gate
            or not self.rotate_dw
        ):
            raise ValueError("Expected paired dense RHT16")


class Partner(Token, Prepare):
    def __init__(self, base, span):
        super().__init__(*base._compile_key)
        self.span = span
        self._compile_key = (*self._compile_key, "tokens", span)


class InlinePartner(Partner):
    scale_draws = Seeded.scale_draws

    def __init__(self, base, span):
        super().__init__(Prepare(*base._compile_key[:-1]), span)
        self.offset = base.offset
        self._compile_key = (*self._compile_key, self.offset)


@contextmanager
def use(span):
    """Restrict substitutions to one capture. Replay no longer invokes Python."""
    if span not in SPANS:
        raise ValueError(span)
    counts = Counter()
    orig_dual = dual.DualGradient
    orig_pair = tile.DenseJoint

    def dy(partials=False, rotated=True):
        if not rotated:
            return orig_dual(partials, rotated)
        counts["dy"] += 1
        return Dual(partials, rotated, span=span)

    def gate(*args, **kwargs):
        counts["gate"] += 1
        return Derivative(*args, **kwargs, span=span)

    def pair(a, b, *args):
        if type(b) not in (Seeded, Prepare) or b.interleaved:
            raise ValueError(f"Unsupported token partner {type(b)}")
        counts["x" if a.interleaved else "z"] += 1
        cls = InlinePartner if isinstance(b, Seeded) else Partner
        return orig_pair(a, cls(b, span), *args)

    with (
        patch.object(dual, "DualGradient", dy),
        patch.object(adj, "Derivative", gate),
        patch.object(tile, "DenseJoint", pair),
    ):
        yield counts
