"""Joint search over the PDL pack grid and the resources of its consumer."""

import argparse
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import probe_projection_turns as turns

lane = turns.lane
live = turns.live
BASE = (*turns.BASE, 2, 2)


def plans():
    yield BASE
    # CTA counts close to multiples of 170 SMs, plus the first two winners.
    for warps in (2, 4):
        for jobs in (5440, 6120, 6144, 6800, 7168, 7480, 8160):
            for order in (0, 1):
                yield warps, jobs, order, 2, 2, 2
    for jobs in (6144, 6800, 7168, 7480):
        for loaders, stages, stripe in [
            (1, 2, 2),
            (1, 3, 2),
            (2, 3, 2),
            (2, 2, 1),
            (1, 2, 1),
        ]:
            yield 4, jobs, 0, stripe, loaders, stages


@lru_cache(maxsize=8)
def gemm(stripe, loaders, stages):
    return lane.probe.compile_variant(
        4,
        2,
        stages,
        64,
        64,
        2,
        stripe,
        1,
        kernel=lane.WarpProjection,
        loader_warps=loaders,
    )


def build(spec):
    warps, jobs, order, stripe, loaders, stages = spec
    if tuple(spec) == BASE:
        return turns.build(turns.BASE)
    assert 5120 <= jobs <= 8192 and jobs % warps == 0
    return turns.TurnPack(512, True, warps, jobs, order), gemm(stripe, loaders, stages)


def sources():
    p = Path(__file__)
    return {**turns.sources(), p.name: sha256(p.read_bytes()).hexdigest()}


def run(reverse, screen):
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with (
        patch.object(live, "slots", adapter),
        patch.object(live, "capture", lane.capture),
        patch.object(lane, "build", build),
    ):
        if screen:
            return turns.study.compare.run(screen, reverse)
        return live.run(reverse, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--screen", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
