"""Screen inline maxima in compiled E32 routed updates."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import screen_situ_adjoint_short as prior
from . import situ_adjoint_peaks as kernel

old = prior.old
screen = prior.screen
restore = old.screen.kernel.rewrite


def build(key, plans, work, ref):
    if key in ("current", "mx"):
        return prior.build(key, plans, work, ref)

    def combine(graph, mode):
        restore(graph, mode)
        kernel.rewrite(graph, key)

    def select(c, names):
        assert names.pop("hidden") == "h128"
        return prior.schedule(c, names)

    with (
        patch.object(old.screen.kernel, "rewrite", combine),
        patch.object(prior.gate, "schedule", select),
    ):
        return prior.build("current", plans, work, ref)


def sources(idx):
    return {
        **prior.sources(idx),
        **{
            p.name: old.prior.signature(p)
            for p in (
                Path(__file__),
                Path(kernel.__file__),
                Path("rtx/kernels/situ_eden.py"),
                Path("rtx/kernels/situ_eden_peaks.py"),
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--large", action="store_true")
    a = p.parse_args()
    idx = 0 if a.large else 5
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(screen, "build", build):
        d = screen.run(
            idx,
            a.reverse,
            [
                "current",
                *[
                    k + suffix
                    for suffix in ("", "_low")
                    for k in ("warp", "cta", "loop", "block")
                ],
            ],
        )
    d["sources"] = sources(idx)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
