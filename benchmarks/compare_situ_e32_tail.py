"""Check the selected E32 gate products against the incumbent and full MXFP8."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import screen_situ_e32_tail as search
from .profile_situ_e32_overlap import profile
from .train_situ_router_projection import signature

trial = search.trial
base = trial.base
ROOT = trial.ROOT / "gate"
PLANS = {0: "joint:x_0_128/s256low/swide", 5: "joint:x_0_128/s256low/short"}


def sources():
    return {
        str(p): signature(p)
        for p in [
            ROOT / "protocol.md",
            *[
                Path("benchmarks") / f"{s}.py"
                for s in (
                    "compare_situ_e32_tail",
                    "screen_situ_e32_tail",
                    "situ_e32_tail",
                    "situ_dx_tail",
                    "profile_situ_e32_overlap",
                    "situ_early_x",
                )
            ],
            Path("rtx/kernels/mxfp8_moe_token_reduce.py"),
            Path("rtx/experimental_ms_eden.py"),
        ]
    }


def run(reverse, idx):
    def build(key, plans, work, ref):
        return search.build(PLANS[idx] if key == trial.PLAN else key, plans, work, ref)

    with patch.object(trial.screen, "build", build):
        data = trial.run(idx, reverse)
    data["tail_sources"] = sources()
    data["tail_plan"] = PLANS[idx]
    return data


def trace(reverse):
    s = trial.screen
    work = base.pub.inputs(s.trace.transfer.CASES[0])
    ref = base.pub.oracle(*work)
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    samples = {}
    for key in (PLANS[0], "current") if reverse else ("current", PLANS[0]):
        arm = search.build(key, s.trace.transfer.plans(0), work, ref)
        arm.opt.restore(work[0][1:3])
        for _ in range(6):
            arm.replay()
        samples[key] = profile(arm, traffic)
        base.valid(arm)
    return {
        "arms": samples,
        "sources": trial.sources(0),
        "tail_sources": sources(),
        "device": str(torch.cuda.get_device_properties(0).uuid),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--trace", action="store_true")
    mode.add_argument("--small", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        d = trace(a.reverse) if a.trace else run(a.reverse, 5 if a.small else 0)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
        f.write("\n")
