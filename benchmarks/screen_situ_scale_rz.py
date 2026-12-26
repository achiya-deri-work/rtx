"""Screen the directed multiply in the three E32 MS-EDEN producers."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import mxfp8_saved, situ_eden
from rtx.kernels.situ_scatter_dy import ScatterRow
from rtx.kernels.situ_token_tile import TokenTile

from . import screen_situ_incoming as previous
from . import situ_scale_rz as scale
from .situ_adjoint_peaks import MaxDerivative

screen = previous.screen
PRODUCERS = {ScatterRow: "r", TokenTile: "t", MaxDerivative: "d"}


def build(key, plans, work, ref):
    if key in ("current", "mx"):
        return previous.build(key, plans, work, ref)
    assert set(key) <= set("rtd")
    compile_one = mxfp8_saved._compile
    seen = set()

    def select(op, types, device):
        role = PRODUCERS.get(type(op))
        if role and role in key:
            seen.add(role)
            with patch.object(situ_eden, "producer_scale_rtz4", scale.scale_rz):
                return compile_one.__wrapped__(op, types, device)
        return compile_one(op, types, device)

    with patch.object(mxfp8_saved, "_compile", select):
        run = previous.build("current", plans, work, ref)
    assert seen == set(key), seen
    return run


def sources(idx):
    return {
        **previous.sources(idx),
        **{
            p.name: previous.prior.old.prior.signature(p)
            for p in (Path(__file__), Path(scale.__file__))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--large", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--keys", nargs="+", default=["r", "t", "d", "rt", "rd", "td", "rtd"]
    )
    a = p.parse_args()
    idx = 0 if a.large else 5
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(screen, "build", build):
        d = screen.run(idx, a.reverse, ["current", *a.keys])
    d["sources"] = sources(idx)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
