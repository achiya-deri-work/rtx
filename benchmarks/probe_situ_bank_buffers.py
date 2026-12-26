"""Swap E32 optimizer graphs on identical gradient, state and layout addresses."""

import argparse
import json
import time
from copy import copy
from pathlib import Path

import torch

from . import profile_situ_e32_pack as profiler

task = profiler.task
base = task.base


def alternative(run):
    assert isinstance(run.opt, task.Grouped)
    alt = copy(run)
    grads = run.values[2:4]
    for g, b in zip(grads, run.opt.banks, strict=True):
        assert g.shape == b.master.shape
    base.Update.__call__(run.opt, grads)
    graph = torch.cuda.CUDAGraph()
    # Keep graph-private scratch independent. All model, gradient, packing
    # and optimizer state tensors belong to the same run.
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        alt.norm = base.Update.__call__(run.opt, grads)
    alt.graphs = (*run.graphs[:2], graph)
    return alt


def run(reverse):
    plans = task.screen.trace.transfer.plans(0)
    work = base.pub.inputs(task.screen.trace.transfer.CASES[0])
    ref = base.pub.oracle(*work)
    runs = {}
    for k in ("separate", *(task.KEYS[::-1] if reverse else task.KEYS)):
        torch.manual_seed(708)
        runs[k] = task.build(k, plans, work, ref)
    base.verify(runs, work, ["grouped", "compact"])
    initial = work[0][1:3]
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    runs["shared"] = alternative(runs["grouped"])
    groups = []
    for i, letters in enumerate(("AB" * 4, *base.pub.ORDERS)):
        if i > 1:
            time.sleep(4)
        group = {"shared": [], "grouped": []}
        for letter in letters:
            k = ("shared", "grouped")[(letter == "B") ^ reverse]
            a = runs[k]
            a.opt.restore(initial)
            torch.manual_seed(772 + 10 * i + len(group[k]))
            group[k].append(base.pub.clock(a, 6, traffic))
        if i:
            groups.append(group)
    # Validate exact changing updates using the same starting state on both
    # paths. Clone the first result before the next graph reuses its storage.
    for k in ("shared", "grouped"):
        a = runs[k]
        a.opt.restore(initial)
        torch.manual_seed(86)
        for _ in range(12):
            a.replay()
        base.valid(a)
        now = [*a.values, a.norm, torch.cuda.get_rng_state()]
        if k == "shared":
            saved = [v.clone() for v in now]
        else:
            for x, y in zip(saved, now, strict=True):
                assert torch.equal(
                    x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)
                )
    records = {}
    for k in ("fresh", "compact", "grouped", "shared"):
        a = runs[k]
        a.opt.restore(initial)
        torch.manual_seed(640)
        for _ in range(5):
            a.replay()
        records[k] = profiler.trace(a, traffic)
        base.valid(a)
        print(
            k,
            [
                (r["kernel"][:36], round(r["us"], 2))
                for r in records[k]["adamw"]
                if r["us"] > 1.9
            ],
            flush=True,
        )
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "reverse": reverse,
        "groups": groups,
        "arms": records,
        "sources": task.sources(0),
        "driver": task.tuned.signature(Path(__file__)),
        "profile": task.tuned.signature(Path(profiler.__file__)),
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
