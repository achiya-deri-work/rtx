"""Paired E32 factor fusion with counterbalanced construction and timing order."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import screen_situ_restore as screen

prior = screen.prior
trial = prior.trial
ROOT = screen.screen.study.ROOT
PLANS = {5: "n_1", 0: "v_1"}


def sources(idx):
    return {
        **screen.sources(idx),
        "driver": prior.signature(Path(__file__)),
        "protocol": prior.signature(ROOT / "protocol.md"),
    }


def run(idx, reverse, mirror):
    def build(key, *args):
        return screen.build(PLANS[idx] if key == trial.PLAN else key, *args)

    orders = {i: list(trial.order(i, reverse)) for i in range(-1, 4)}
    arms = trial.ARMS[::-1] if mirror else trial.ARMS
    with (
        patch.object(trial.screen, "build", build),
        patch.object(trial, "ARMS", arms),
        patch.object(trial, "order", lambda g, rev: orders[g]),
    ):
        d = trial.run(idx, reverse)
    d.update(fused_sources=sources(idx), fused_plan=PLANS[idx], mirror=mirror)
    return d


def trace(idx, reverse):
    t = trial.screen.trace.transfer
    work = prior.base.pub.inputs(t.CASES[idx])
    ref = prior.base.pub.oracle(*work)
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    arms = {}
    for name in (PLANS[idx], "current") if reverse else ("current", PLANS[idx]):
        arm = screen.build(name, t.plans(idx), work, ref)
        arm.opt.restore(work[0][1:3])
        torch.manual_seed(870)
        for _ in range(6):
            arm.replay()
        arms[name] = prior.profile(arm, traffic)
        prior.base.valid(arm)
    return {
        "arms": arms,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "sources": sources(idx),
        "case": idx,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--large", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--mirror", action="store_true")
    mode.add_argument("--trace", action="store_true")
    a = p.parse_args()
    idx = 0 if a.large else 5
    with torch.cuda.stream(torch.cuda.Stream()):
        d = trace(idx, a.reverse) if a.trace else run(idx, a.reverse, a.mirror)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
