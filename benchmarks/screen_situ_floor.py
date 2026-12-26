"""Screen E32 exact dY movement and 4/6 partner schedules in compiled updates."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_situ_e32_floor as study
from . import situ_floor_dy as kernel
from . import situ_partner_rng as partners
from . import situ_partner_store as store
from . import situ_slot_dy as slot

prior = study.prior
screen = prior.trial.screen
KEYS = [
    "current",
    "current/2",
    "current/4",
    "safe128",
    "safe128/4",
    "safe256",
    "pair_32_0",
    "safe_32_0",
    "fast_32_0",
    "basic_32_0",
    "safe_64_128",
]


def build(key, plans, work, ref):
    idx = study.IDX if work[1].shape[1] == 512 else 0
    if key == "mx":
        return prior.search.build("mx", plans, work, ref)
    if key == "current":
        return prior.search.build(prior.PLANS[idx], plans, work, ref)
    dy, *schedule = key.split("+")
    calls = set()

    def prepare(g, inv, index, signs, out, copy, variant):
        assert variant == "tile_64_128_0" and copy is None
        calls.add("dy")
        kernel.prepare(g, inv, index, signs, out, dy)

    def select(p, gradient, c, t, routes):
        role = "z" if routes else "x"
        calls.add(role)
        config = schedule[int(not routes)]
        if config == "base":
            return store.situ_partner_tile.PartnerTile(p, gradient, c, t, routes)
        tile, flags = config.split("_")
        return store.Stores(
            p,
            gradient,
            *{"a": (32, 128), "b": (64, 128), "c": (64, 256)}[tile],
            routes,
            compact="s" in flags,
            early="p" in flags,
            wide="v" in flags,
        )

    with (
        patch.object(slot, "prepare", prepare),
        patch.object(
            partners, "PartnerTile", select if schedule else partners.PartnerTile
        ),
    ):
        arm = prior.search.build(prior.PLANS[idx], plans, work, ref)
    assert calls == ({"dy", "x", "z"} if schedule else {"dy"})
    return arm


def sources(idx):
    return {
        **prior.sources(),
        **prior.trial.sources(idx),
        **{
            p.name: prior.signature(p)
            for p in (
                Path(__file__),
                Path(kernel.__file__),
                Path(store.__file__),
                Path(study.__file__),
                Path("benchmarks/situ_wide_dy.py"),
                Path("rtx/kernels/situ_scatter_dy.py"),
                Path("rtx/kernels/situ_token_tile.py"),
                Path("rtx/kernels/situ_partner_tile.py"),
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--large", action="store_true")
    p.add_argument("--keys", nargs="+", default=KEYS[1:])
    a = p.parse_args()
    idx = 0 if a.large else study.IDX
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(screen, "build", build):
        d = screen.run(idx, a.reverse, ["current", *a.keys])
    d["sources"] = sources(idx)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
