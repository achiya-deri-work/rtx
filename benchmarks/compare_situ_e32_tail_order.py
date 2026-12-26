"""Counterbalance construction order while holding the timing order fixed."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_e32_tail as task


def run(reverse):
    trial = task.trial
    orders = {i: list(trial.order(i, reverse)) for i in range(-1, 4)}
    with (
        patch.object(trial, "ARMS", trial.ARMS[::-1]),
        patch.object(trial, "order", lambda g, rev: orders[g]),
    ):
        d = task.run(reverse, 0)
    assert list(d["setup_s"]) == list(trial.ARMS if reverse else trial.ARMS[::-1])
    d["driver"] = task.signature(Path(__file__))
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        d = run(a.reverse)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
