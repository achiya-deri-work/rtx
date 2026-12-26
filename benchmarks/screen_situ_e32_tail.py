"""Screen split E32 input transform and gradient branches with exact state checks."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_e32 as trial
from . import situ_e32_tail as tail

screen = trial.screen
original = screen.build
schedule = screen.schedule


def build(key, plans, work, ref):
    if key == "current":
        return original(trial.PLAN, plans, work, ref)
    if key == "mx":
        return original(key, plans, work, ref)
    key, *config = key.split("/")

    def select(c, names):
        if config:
            names.update(dx=config[0], gate=config[1])
        return schedule(c, names)

    with (
        patch.object(screen, "schedule", select),
        patch.object(screen, "Routing", tail.Routing),
    ):
        return original(trial.PLAN + "+fork:" + key, plans, work, ref)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("idx", type=int, choices=(0, 5))
    p.add_argument(
        "--keys",
        nargs="+",
        default=[
            "dx_64_256",
            "dw_64_256",
            "serial_64_256",
            "split_64_256",
            "join_64_256",
            "dx_64_128",
            "dw_64_128",
            "dx_32_128",
            "dw_32_128",
        ],
    )
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(screen, "build", build):
        r = screen.run(args.idx, args.reverse, ["current", *args.keys])
    with args.out.open("x") as f:
        json.dump(r, f, allow_nan=False)
