"""Check row-scale fusion using the existing E32 layer screens."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import screen_situ_floor as screen
from . import situ_floor_restore as kernel

prior = screen.prior
original = prior.search.tail.rewrite


def build(key, plans, work, ref):
    if key in ("current", "mx"):
        return screen.build(key, plans, work, ref)
    key, _, z = key.partition("+")
    count = 0

    def fused(graph, variant):
        nonlocal count
        original(graph, variant)
        kernel.rewrite(graph, key)
        count += 1

    original_partner = kernel.rng.PartnerTile

    def choose(p, g, c, t, routes):
        if not routes or not z:
            return original_partner(p, g, c, t, routes)
        assert routes == 4
        return kernel.StartZ(p, g, c, t, routes, int(z))

    with (
        patch.object(prior.search.tail, "rewrite", fused),
        patch.object(kernel.rng, "PartnerTile", choose),
    ):
        arm = screen.build("current", plans, work, ref)
    assert count == 1
    return arm


def sources(idx):
    return {
        **screen.sources(idx),
        **{p.name: prior.signature(p) for p in (Path(__file__), Path(kernel.__file__))},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--large", action="store_true")
    p.add_argument(
        "--keys",
        nargs="+",
        default=[f"{v}_{j}" for v in ("n", "w") for j in (0, 1, 2, 4, 6, 10)],
    )
    a = p.parse_args()
    idx = 0 if a.large else screen.study.IDX
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(screen.screen, "build", build),
    ):
        d = screen.screen.run(idx, a.reverse, ["current", *a.keys])
    d["sources"] = sources(idx)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
