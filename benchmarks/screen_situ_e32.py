"""Screen exact full updates after choosing isolated E32 gradient schedules."""

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch._inductor import config

from . import profile_situ_e32 as trace
from . import situ_e32_dy as dy  # noqa: F401
from . import situ_e32_overlap as overlap
from . import situ_e32_seed, situ_slot_dy
from .situ_backward_order import InputFirst
from .situ_e32_gemm import schedule

base = trace.base


class Routing(situ_slot_dy.DirectSeeds, InputFirst):
    def __init__(self, key):
        super().__init__(key.split("+")[0])
        self.opts = key.split("+")[1:]
        self.hits = 0

    def __call__(self, graph):
        if self.variant == "current":
            InputFirst.__call__(self, graph)
            return
        prev = self.hits
        super().__call__(graph)
        if self.hits == prev:
            return
        if self.variant != "tile":
            (node,) = graph.find_nodes(
                op="call_function", target=torch.ops.rtx_study.direct_dy.default
            )
            node.target = torch.ops.rtx_study.mixed_e32_dy.default
            graph.lint()
        if "seed" in self.opts:
            situ_e32_seed.rewrite(graph)
            self.counts["seed"] += 1
        for option in self.opts:
            if option in ("peaks", "peaks1", "hidden", "hidden1"):
                overlap.merge(graph, option.rstrip("1"), option.endswith("1"))
                self.counts["overlap"] += 1


def build(key, plans, work, ref):
    if key == "mx":
        return trace.build("mx", plans, work, ref)
    rewrite = Routing(key)
    if "seed" in rewrite.opts:
        situ_e32_seed.prepare()
    c = work[1].shape[1]
    plans = plans.copy()
    names = {}
    for v in rewrite.opts:
        if v == "z64":
            plans["nv"] = replace(plans["nv"], z_tile="64x64x256")
        if v == "x":
            plans["nv"] = replace(
                plans["nv"], x_tile="64x32x128" if c == 1024 else "64x64x256"
            )
        if v == "swap":
            plans["nv"] = replace(
                plans["nv"], adjoint="paired_fma" if c == 1024 else "paired_stream"
            )
        if v == "all":
            names.update(
                hidden="h128",
                gate="wide128" if c == 1024 else "wide",
                down="wide" if c == 1024 else "short",
                dx="freefull256" if c == 1024 else "full256short",
            )
        if v.startswith("dx_"):
            names["dx"] = v[3:]
    with (
        schedule(c, names),
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        patch.object(base, "RoutedWriter", trace.task.finish.Writer),
    ):
        run = base.build("staged", plans, work, ref)
    assert rewrite.counts["routed"] == rewrite.counts[
        "input_first"
    ] == 1 and rewrite.hits == int(key != "current")
    return run


def run(idx, reverse, keys):
    shape = trace.transfer.CASES[idx]
    plans = trace.transfer.plans(idx)
    work = base.pub.inputs(shape)
    ref = base.pub.oracle(*work)
    runs = {}
    setup = {}
    for key in keys[::-1] if reverse else keys:
        print("build", key, flush=True)
        start = time.monotonic()
        runs[key] = build(key, plans, work, ref)
        setup[key] = time.monotonic() - start
    base.verify(
        {
            "separate": runs["current"],
            **{k: v for k, v in runs.items() if k != "current"},
        },
        work,
        [k for k in runs if k != "current"],
    )
    for arm in runs.values():
        arm.opt.restore(work[0][1:3])
    samples = {k: [] for k in runs}
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    rng = random.Random(452)
    for i in range(16):
        for key in rng.sample(list(runs), len(runs)):
            torch.manual_seed(987 + i)
            row = base.pub.clock(runs[key], 6, traffic)
            if i >= 4:
                samples[key].append(row)
    for key, arm in runs.items():
        base.valid(arm)
        base.equal(arm, runs["current"])
        print(
            key,
            [round(median(x) * 1000, 3) for x in zip(*samples[key], strict=True)],
            flush=True,
        )
    return {
        "shape": shape,
        "case": idx,
        "ms": samples,
        "setup": setup,
        "checks": {k: v.checks for k, v in runs.items()},
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("idx", type=int, choices=(0, 5))
    p.add_argument(
        "--keys", nargs="+", default=["current", "tile", "32_512_1", "32_512_128"]
    )
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(a.idx, a.reverse, a.keys)
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
