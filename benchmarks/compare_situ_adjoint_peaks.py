"""Paired E32 gradient maxima with both graph construction orders."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import screen_situ_adjoint_peaks as screen

old = screen.old
ROOT = old.ROOT / "adjoint"
PLAN = "cta_low"


def sources(idx):
    return {
        **screen.sources(idx),
        **{
            str(p): old.prior.signature(p)
            for p in (Path(__file__).relative_to(Path.cwd()), ROOT / "protocol.md")
        },
    }


def run(idx, reverse, mirror, trace):
    def build(key, *args):
        return screen.build(PLAN if key == old.PLANS[idx] else key, *args)

    with patch.object(old.screen, "build", build):
        d = old.trace(idx, reverse) if trace else old.run(idx, reverse, mirror)
    d.update(adjoint_sources=sources(idx), adjoint_plan=PLAN)
    if trace:
        d["arms"][PLAN] = d["arms"].pop(old.PLANS[idx])
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--large", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--trace", action="store_true")
    group.add_argument("--mirror", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        d = run(0 if a.large else 5, a.reverse, a.mirror, a.trace)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
