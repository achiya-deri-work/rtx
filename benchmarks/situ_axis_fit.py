"""H128 study of forward weight clipping and nearest adjoint scales."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import load_bf4

from . import situ_axis_rng, situ_down_save
from .compare_situ_axis_tiles import schedule
from .compare_situ_axis_zero import Safe
from .situ_one_pass import Stream


@dataclass(frozen=True)
class Fit(Stream):
    """A second 16x16 candidate that allows clipped peaks in both layouts."""

    low = 4.375
    extra = False

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, True)
        best = self._e4m3_scale(peak * Float32(1024 / self.low))
        loss, packed = self._candidate(
            values, best.to(Float32) * Float32(1 / 1024), True
        )
        for j in cutlass.range_constexpr(2 if self.extra else 1):
            alt = self._e4m3_scale(peak * Float32(1024 / (6.75 if j == 0 else 6)))
            err, code = self._candidate(
                values, alt.to(Float32) * Float32(1 / 1024), True
            )
            if err < loss:
                loss, packed, best = err, code, alt
        return packed, best.bitcast(Uint8)


class Tail(Fit):
    low = 6.0


class Three(Fit):
    extra = True


class Nearest(situ_axis_rng.Inline):
    @cute.jit
    def round_word(self, tmp, scale, uniforms, i):
        src = load_bf4(tmp, i)
        word = Int32(0)
        for j in cutlass.range_constexpr(2):
            packed = nvvm.inline_ptx_hl(
                "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r1};",
                write_only_types=[Int16],
                read_only_args=[src[2 * j + 1] / scale, src[2 * j] / scale],
            )
            word |= (Int32(packed) & 65535) << (16 * j)
        return word


def unused(ref):
    # Keep the study ABI without a seed launch. Nearest never reads this tensor.
    return ref.new_empty((2,), dtype=torch.int32)


BANKS = {"base": Stream, "fit": Fit, "tail": Tail, "three": Three}


@contextmanager
def policy(name):
    bank, rounding = name.split("_")
    if rounding not in ("sr", "rn"):
        raise ValueError(rounding)
    inline, key = (
        (Nearest, unused)
        if rounding == "rn"
        else (situ_axis_rng.Inline, situ_axis_rng.draw_key)
    )
    with (
        schedule("x64+pairss+rng"),
        patch.object(situ_down_save, "Stream", BANKS[bank]),
        patch.object(situ_axis_rng, "Direct", Safe),
        patch.object(situ_axis_rng, "Inline", inline),
        patch.object(situ_axis_rng, "draw_key", key),
    ):
        yield
