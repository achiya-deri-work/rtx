"""Profile clipping and optimizer kernels with the paired E32 graphs resident."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from . import compare_situ_adjoint_peaks as trial
from .profile_situ_e32_pack import trace


def run(reverse):
    idx = 0
    t = trial.old.trial
    plans = t.screen.trace.transfer.plans(idx)
    work = t.base.pub.inputs(t.screen.trace.transfer.CASES[idx])
    ref = t.base.pub.oracle(*work)
    arms = {}
    for key in t.ARMS[::-1] if reverse else t.ARMS:
        arms[key] = trial.screen.build(
            trial.PLAN if key == "candidate" else key, plans, work, ref
        )
    t.base.verify(
        {"separate": arms["current"], "mx": arms["mx"], "candidate": arms["candidate"]},
        work,
        ["candidate"],
    )
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    data = {}
    for k in ("current", "candidate"):
        arm = arms[k]
        arm.opt.restore(work[0][1:3])
        torch.manual_seed(639)
        for _ in range(6):
            arm.replay()
        records = trace(arm, traffic)["adamw"]
        t.base.valid(arm)
        data[k] = {
            "adamw": records,
            "gradients": [g.data_ptr() % (2**22) for g in arm.values[2:4]],
        }
        print(
            k,
            data[k]["gradients"],
            [
                (e["kernel"][:50], round(median(e["samples"]), 3))
                for e in records
                if e["us"] > 1.6
            ],
        )
    t.base.equal(arms["current"], arms["candidate"])
    return {
        "profile": trial.old.prior.signature(Path(__file__)),
        "sources": trial.sources(idx),
        "reverse": reverse,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "arms": data,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        d = run(a.reverse)
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
