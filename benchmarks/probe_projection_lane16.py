"""Fit a K16 per thread with the native BF16 residual and warp store."""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtx.kernels.projection_pipeline import WarpProjection
from rtx.kernels.projection_warp import NativePack

from . import compare_projection_bf16 as study
from .probe_projection_wide_pack import Wide

live = study.live
probe = study.slots.probe
BASE = (2, 12, 0, 4)


@dataclass(frozen=True)
class Lane16(Wide):
    # One lane owns two eight-value losses in the same reduction order
    # as the pair of lanes 16 apart in NativePack.
    _local_candidate = NativePack._local_candidate


@dataclass(frozen=True)
class Lane8(NativePack):
    pack_warps: int = 12


def plans():
    yield BASE
    for warps in (4, 6, 8, 12, 16, 24, 32):
        if warps != 12:
            yield 2, warps, 0, 4
        for layout in (1, 2):
            yield 2, warps, layout, 8
            if warps in (6, 8, 16):
                yield 2, warps, layout, 4
                yield 1, warps, layout, 8


@lru_cache(maxsize=2)
def gemm(stripe):
    return probe.compile_variant(
        4, 2, 2, 64, 64, 2, stripe, 1, kernel=WarpProjection, loader_warps=2
    )


def build(spec):
    stripe, warps, layout, words = spec
    packer = (
        (NativePack(512, True) if spec == BASE else Lane8(512, True, warps))
        if not layout
        else Lane16(512, True, warps, layout, words)
    )
    return packer, gemm(stripe)


def capture(inputs, op, spec):
    pack, fn = build(spec)
    adapter = SimpleNamespace(
        product=lambda _: fn, compact=SimpleNamespace(pack=lambda *_: pack)
    )
    with patch.object(live, "slots", adapter):
        return study.capture_standard(inputs, op, spec)


def sources():
    files = [
        __file__,
        "benchmarks/probe_projection_wide_pack.py",
        "rtx/kernels/projection_warp.py",
        "rtx/kernels/projection_pipeline.py",
        "rtx/kernels/pingpong.py",
        probe.__file__,
    ]
    return {
        **study.sources(),
        **{p.name: sha256(p.read_bytes()).hexdigest() for p in map(Path, files)},
    }


def run(reverse, screen, kernels):
    if kernels:

        def builder(x, w, spec, copies):
            if len(spec) == 8:
                return probe.default_build(x, w, spec, copies)
            return probe.build(x, w, *build(spec), copies)

        return dict(probe.screen(list(plans()), 8, builder), source=sources())
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with patch.object(live, "slots", adapter), patch.object(live, "capture", capture):
        if screen:
            return study.compare.run(screen, reverse)
        return live.run(reverse, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--kernels", action="store_true")
    p.add_argument("--screen", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.reverse, a.screen, a.kernels)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
