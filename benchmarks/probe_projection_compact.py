"""Test D512 joint-quant math and the number of dedicated producer warps."""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
from cutlass import cute

from . import probe_projection_bits as bits
from .probe_projection_wide_pack import Wide

probe = bits.probe


@dataclass(frozen=True)
class CompactWide(Wide):
    arithmetic: int = 2
    candidate = bits.HandoffPack._local_candidate
    _local_candidate = bits.Bits._local_candidate


@lru_cache(maxsize=12)
def product(stripe, producers):
    if producers not in (1, 2, 4):
        raise ValueError(producers)
    if producers == 4:
        return probe.compile_variant(4, 2, 2, 64, 64, 2, stripe, 1)
    # All 256 math threads still participate in every release and store.
    # Static register allocation. Avoid whole-group setmaxnreg instructions
    # with a partial producer warp group. Only warp 8 performs TMA loads.
    with (
        patch.object(cute.arch, "setmaxregister_increase", lambda n: None),
        patch.object(cute.arch, "setmaxregister_decrease", lambda n: None),
    ):
        return probe.compile_variant(
            4, 2, 2, 64, 64, 2, stripe, 1, loader_warps=producers
        )


def pack(warps, style):
    if style == "ref":
        return bits.HandoffPack(512, True)
    if style == "wide":
        return CompactWide(512, True, warps, 1, 8)
    if style in ("clamp", "bits"):
        return bits.Bits(512, True, warps, style == "clamp", 2)
    raise ValueError(style)


def build(x, w, spec, copies):
    if len(spec) == 8:
        stripe, producers, style, warps = spec[6], 4, "ref", 8
    else:
        stripe, producers, style, warps = spec
    return probe.build(x, w, pack(warps, style), product(stripe, producers), copies)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    plans = [
        (s, m, style, warps)
        for s in (1, 2)
        for m in (1, 2, 4)
        for style in ("ref", "bits", "clamp", "wide")
        for warps in (
            (4, 8, 16) if style == "wide" else ((6, 8, 12) if style != "ref" else (8,))
        )
    ]
    if args.smoke:
        plans = [(1, 1, "ref", 8), (1, 1, "wide", 8)]
    with torch.cuda.stream(torch.cuda.Stream()):
        out = probe.screen(plans, 8, build)
    with args.out.open("x") as f:
        json.dump(out, f, allow_nan=False)
