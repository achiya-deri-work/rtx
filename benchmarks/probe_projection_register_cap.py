"""Measure D512 packing register pressure with the compact TMA consumer fixed."""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
from cutlass import cute

from rtx.kernels import mxfp8_saved as saved

from . import probe_projection_compact as compact

uncached = saved._compile.__wrapped__


@dataclass(frozen=True)
class Capped(compact.bits.Bits):
    # Keep independent symbol names for inspection of generated cubins.
    cap: int = 32


@lru_cache(maxsize=32)
def capped(op, types, device):
    compile_op = cute.compile

    def with_options(*args, options):
        return compile_op(
            *args,
            options=options
            + f" --ptxas-options '-O3 -v --maxrregcount={op.cap} --override-directive-values'",
        )

    # Keep the ordinary compiler's cache separate for the uncapped reference.
    with patch.object(cute, "compile", with_options):
        return uncached(op, types, device)


def build(x, w, spec, copies):
    if len(spec) == 8 or spec[-1] == 0:
        return compact.build(x, w, spec if len(spec) == 8 else spec[:4], copies)
    stripe, producers, style, warps, cap = spec
    assert style == "clamp"
    op = Capped(512, True, warps, True, 2, cap)
    fn = compact.product(stripe, producers)

    def dispatch(kernel, types, device):
        assert op == kernel
        return capped(kernel, types, device)

    with patch.object(saved, "_compile", dispatch):
        return compact.probe.build(x, w, op, fn, copies)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    plans = [(2, 2, "clamp", n, cap) for cap in (0, 32, 36) for n in (4, 6, 8, 12, 16)]
    with torch.cuda.stream(torch.cuda.Stream()):
        out = compact.probe.screen(plans, 8, build)
    with args.out.open("x") as f:
        json.dump(out, f, allow_nan=False)
