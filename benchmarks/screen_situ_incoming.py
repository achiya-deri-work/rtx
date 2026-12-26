"""Compare early dY scale reductions to the direct derivative schedule."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import screen_situ_adjoint_peaks as prior
from . import situ_incoming_peaks as kernel

screen = prior.screen


def build(key, plans, work, ref):
    if key == "mx":
        return prior.build(key, plans, work, ref)
    if key == "current":
        return prior.build("cta_low", plans, work, ref)

    before = prior.kernel.rewrite

    def combine(graph, mode):
        before(graph, mode)
        kernel.rewrite(graph, key)

    with patch.object(prior.kernel, "rewrite", combine):
        return prior.build("cta_low", plans, work, ref)


def sources(idx):
    return {
        **prior.sources(idx),
        **{
            p.name: prior.old.prior.signature(p)
            for p in (Path(__file__), Path(kernel.__file__))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--large", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--keys",
        nargs="+",
        default=[
            s + "_" + f for s in ("tail", "early", "side") for f in ("tile", "row")
        ],
    )
    a = p.parse_args()
    idx = 0 if a.large else 5
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(screen, "build", build):
        d = screen.run(idx, a.reverse, ["current", *a.keys])
    d["sources"] = sources(idx)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
