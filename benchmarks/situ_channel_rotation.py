"""Experimental SiTU rotations along the contracted channels of dX GEMMs."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
from cutlass import Float32, cute

from . import situ_token_rotation as tok

# Spans for down dX, gate/up dX, both dW. Keep scale groups of 16.
PLANS = {
    "16": (16, 16, 16),
    "1": (16, 16, 1),
    "down": (1, 16, 16),
    "gate": (16, 1, 16),
    "both": (1, 1, 16),
    "four": (4, 4, 16),
    "all": (1, 1, 1),
}


class Channels:
    original = tok.Codec.wide_rotate

    @cute.jit
    def wide_rotate(self, values, signs, presigned: cutlass.Constexpr = False):
        # Only dW is signed on the way to shared memory. The row operand
        # uses separate signs indexed by channel, shared with the weights.
        size = self.tokens if cutlass.const_expr(presigned) else self.channels
        if cutlass.const_expr(size == 16):
            self.original(values, signs, presigned)
        else:
            if cutlass.const_expr(not presigned):
                start = cute.arch.lane_idx() % 8 * 16
                for j in cutlass.range_constexpr(16):
                    factor = Float32(1)
                    if signs[start + j] < Float32(0.5):
                        factor = Float32(-1)
                    values[j] *= factor
            for level in cutlass.range_constexpr(size.bit_length() - 1):
                step = 1 << level
                for i in cutlass.range_constexpr(8):
                    lo = i // step * 2 * step + i % step
                    hi = lo + step
                    x, y = values[lo], values[hi]
                    values[lo], values[hi] = x + y, x - y
            if cutlass.const_expr(size > 1):
                for j in cutlass.range_constexpr(16):
                    values[j] *= Float32(size**-0.5)


@dataclass(frozen=True)
class Dual(Channels, tok.dual.DualGradient):
    channels: int = 16
    tokens: int = 16


@dataclass(frozen=True)
class Derivative(Channels, tok.adj.Derivative):
    channels: int = 16
    tokens: int = 16

    def __post_init__(self):
        super().__post_init__()
        if (
            self.direction != "paired"
            or self.vpl != 16
            or self.rotation_size != 16
            or self.reuse_gate
            or not self.rotate_dw
        ):
            raise ValueError("Expected dense paired RHT16")


@contextmanager
def use(key):
    if key not in PLANS:
        raise ValueError(key)
    down, gate, tokens = PLANS[key]
    counts = Counter()
    original = tok.dual.DualGradient
    joint = tok.tile.DenseJoint

    def dy(partials=False, rotated=True):
        if not rotated:
            return original(partials, rotated)
        counts["dy"] += 1
        return Dual(partials, rotated, channels=down, tokens=tokens)

    def derivative(*args, **kwargs):
        counts["gate"] += 1
        return Derivative(*args, **kwargs, channels=gate, tokens=tokens)

    def pair(a, b, *args):
        if (
            type(a) not in (tok.Seeded, tok.Prepare)
            or type(a) is not type(b)
            or b.interleaved
        ):
            raise ValueError("Expected packed dense SiTU partners")
        counts["x" if a.interleaved else "z"] += 1
        cls = tok.InlinePartner if type(a) is tok.Seeded else tok.Partner
        return joint(cls(a, gate if a.interleaved else down), cls(b, tokens), *args)

    with (
        patch.object(tok.dual, "DualGradient", dy),
        patch.object(tok.adj, "Derivative", derivative),
        patch.object(tok.tile, "DenseJoint", pair),
    ):
        yield counts
