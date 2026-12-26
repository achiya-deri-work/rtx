"""Trace the E32 H128 backward pass with AdamW-owned weights and full MXFP8."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import compare_situ_adam_finish as task
from .profile_situ_writeback import profile

base = task.base
transfer = task.transfer
ROOT = task.ROOT / "backward"


def build(key, cfg, work, ref):
    rewrite = transfer.InputFirst(("routed",), share_gradient=False)
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        patch.object(base, "RoutedWriter", task.finish.Writer),
    ):
        run = base.build("staged" if key == "nv" else "mx", cfg, work, ref)
    assert rewrite.counts["routed"] == rewrite.counts["input_first"] == int(key == "nv")
    run.opt.restore(work[0][1:3])
    return run


def run(idx, reverse):
    plans = transfer.plans(idx)
    work = base.pub.inputs(transfer.CASES[idx])
    ref = base.pub.oracle(*work)
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    out = {}
    for key in ("mx", "nv") if reverse else ("nv", "mx"):
        arm = build(key, plans, work, ref)
        for _ in range(5):
            arm.replay()
        base.valid(arm)
        trace = profile(arm, traffic, False)
        base.valid(arm)
        out[key] = {"trace": trace, "checks": arm.checks, "memory": arm.peak}
    return {
        "case": idx,
        "shape": transfer.CASES[idx],
        "sources": task.sources(idx),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "arms": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0, 5) if a.reverse else (5, 0):
            result = run(i, a.reverse)
            with (a.out / f"trace{i}gpu{int(a.reverse)}.json").open("x") as f:
                json.dump(result, f, allow_nan=False)
