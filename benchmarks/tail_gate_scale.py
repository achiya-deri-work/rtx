"""Experimental native SiTU 1x16 X and gate/up packing on the D512 training path."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cutlass
from cutlass import Float8E4M3FN, Float32, Int32, Uint8, cute

from rtx.kernels import situ_eden as kernels

# Include /6 and /4 in that order so exact ties keep the incumbent bytes.
# signed offsets use E4M3 storage codes, not uniformly spaced real values.
POLICIES = {
    "full": ((6, -1), (6, 1), (4, -1), (4, 1)),
    "near6": ((6, -1), (6, 1)),
    "near4": ((4, -1), (4, 1)),
    "selected": ((0, -1), (0, 1)),
    "lower": ((6, -1), (4, -1)),
    "upper": ((6, 1), (4, 1)),
}
MODES = {"linear_native_row": "x", "linear_gu_row": "w"}
original = kernels.prepare


def source():
    return sha256(
        Path(__file__).read_bytes() + Path(kernels.__file__).read_bytes()
    ).hexdigest()


class Grid(kernels.Prepare):
    def __init__(self, choice, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.coalesced or self.square or self.segment or self.observe:
            raise ValueError("Only dense coalesced row packs")
        self.extra_codes = POLICIES[choice]
        self._compile_key = (*self._compile_key, choice)

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        s6 = self._e4m3_scale(peak / (Float32(6) * outer))
        s4 = self._e4m3_scale(peak / (Float32(4) * outer))
        best, word = self._candidate(values, s6.to(Float32) * outer, False)
        err, alt = self._candidate(values, s4.to(Float32) * outer, False)
        scale = s6.bitcast(Uint8)
        if err < best:
            best, word, scale = err, alt, s4.bitcast(Uint8)
        chosen = scale
        for i in cutlass.range_constexpr(len(self.extra_codes)):
            center = chosen
            if cutlass.const_expr(self.extra_codes[i][0] == 6):
                center = s6.bitcast(Uint8)
            elif cutlass.const_expr(self.extra_codes[i][0] == 4):
                center = s4.bitcast(Uint8)
            v = Int32(center) + Int32(self.extra_codes[i][1])
            code = Uint8(cutlass.max(8, cutlass.min(126, v)))
            f = code.bitcast(Float8E4M3FN).to(Float32) * outer
            e, q = self._candidate(values, f, False)
            if e < best:
                best, word, scale = e, q, code
        return word, scale


@lru_cache(maxsize=64)
def factory(choice, mode, *args, **kwargs):
    return Grid(choice, mode, *args, **kwargs)


@contextmanager
def packing(choice, scope="xw"):
    if choice not in POLICIES or scope not in ("x", "w", "xw"):
        raise ValueError((choice, scope))

    def build(mode, *args, **kwargs):
        if mode in MODES and MODES[mode] in scope:
            return factory(choice, mode, *args, **kwargs)
        return original(mode, *args, **kwargs)

    with patch.object(kernels, "prepare", build):
        yield
