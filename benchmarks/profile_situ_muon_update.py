"""Attribute E128 Muon costs using CUDA events embedded in captured updates."""

import argparse
import itertools
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import compare_situ_live_loop as pair
from . import situ_dense_muon as dense
from . import situ_h128_muon as expert


def update_model(key):
    control = pair.control
    args = control.configuration("muon", control.study.load(control.REFERENCE))
    with control.study.scale.wide_repair_plans():
        model = pair.job.build(args, key)
    opt = pair.job.Update(model, "muon", args.schedules, group_dense_muon=True)
    for p in opt.params:
        p.grad = torch.randn_like(p) * 0.0001
    return opt


def capture(opt, annotated):
    graph = torch.cuda.CUDAGraph()
    events = []

    def tick(tag):
        ev = torch.cuda.Event(enable_timing=True, external=True)
        ev.record()
        events.append((tag, ev))

    def before(tag, fn):
        def wrapper(*args, **kwargs):
            tick(tag)
            return fn(*args, **kwargs)

        return wrapper

    launch = expert.launch

    def record(op, *args):
        if isinstance(op, expert.SymGram):
            key = "polynomial" if op.poly else "gram"
        elif isinstance(op, expert.BF16Apply):
            key = "publish" if op.publish_unroll else "apply"
        else:
            key = "normalize"
        tick(key)
        launch(op, *args)

    with ExitStack() as stack:
        if annotated:
            stack.enter_context(
                patch.object(opt.adam, "step", before("ordinary", opt.adam.step))
            )
            stack.enter_context(
                patch.object(dense, "grouped", before("dense", dense.grouped))
            )
            stack.enter_context(
                patch.object(pair.job, "launch", before("momentum", pair.job.launch))
            )
            stack.enter_context(
                patch.object(expert, "solve", before("norm", expert.solve))
            )
            stack.enter_context(patch.object(expert, "launch", record))
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            if annotated:
                tick("clip_and_prepare")
            norm = opt()
            if annotated:
                tick("end")
    return graph, events, norm


def profile(key):
    opt = update_model(key)
    for _ in range(4):
        opt()
    graphs = [capture(opt, v) for v in (False, True)]
    times = []
    for i in range(22):
        for mode in [0, 1] if i % 2 == 0 else [1, 0]:
            g, events, norm = graphs[mode]
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(8):
                g.replay()
            b.record()
            b.synchronize()
            if i < 2:
                continue
            costs = defaultdict(float)
            for (k, l), (_, r) in itertools.pairwise(events):
                costs[k] += l.elapsed_time(r)
            times.append({"mode": mode, "total": a.elapsed_time(b) / 8, **costs})
    assert torch.isfinite(norm) and all(torch.isfinite(t).all() for t in opt.state())
    for mode in (0, 1):
        rows = [r for r in times if r["mode"] == mode]
        print(
            key, {k: round(median(r[k] for r in rows), 5) for k in rows[0]}, flush=True
        )
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pair.control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = {key: profile(key) for key in ("publish", "mx")}
    with args.out.open("x") as f:
        json.dump(
            {
                "torch": str(torch.__version__),
                "device": str(torch.cuda.get_device_properties(0).uuid),
                "samples": data,
            },
            f,
            allow_nan=False,
        )
