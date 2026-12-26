"""Capture both precision paths at the 4096-token E32 training floor."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_situ_e32_tail as prior

ROOT = prior.ROOT / "floor"
IDX = 5
PLAN = prior.PLANS[IDX]


def capture(reverse):
    transfer = prior.trial.screen.trace.transfer
    base = prior.base
    work = base.pub.inputs(transfer.CASES[IDX])
    oracle = base.pub.oracle(*work)
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    records = {}
    for key in ("mx", PLAN) if reverse else (PLAN, "mx"):
        arm = prior.search.build(key, transfer.plans(IDX), work, oracle)
        arm.opt.restore(work[0][1:3])
        torch.manual_seed(870)
        for _ in range(6):
            arm.replay()
        records[key] = prior.profile(arm, traffic)
        base.valid(arm)
    return {
        "arms": records,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "sources": prior.trial.sources(IDX),
        "tail_sources": prior.sources(),
        "driver": prior.signature(Path(__file__)),
        "torch": str(torch.__version__),
        "reverse": reverse,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = capture(args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
