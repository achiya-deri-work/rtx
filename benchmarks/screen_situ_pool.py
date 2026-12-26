"""Test independent dY and down dW overlap in H128 routed updates."""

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
from . import situ_pool_overlap as ops
from .situ_backward_order import InputFirst

base = trace.base
KEYS = (
    "current",
    "tile",
    "row",
    "s64",
    "s256",
    "hidden",
    "weight",
    "tile+hidden",
    "tile+weight",
)


class Schedule(InputFirst):
    def __init__(self, key):
        super().__init__(("routed",), share_gradient=False)
        self.variant = key

    def __call__(self, graph):
        super().__call__(graph)
        ops.rewrite(graph, self.variant, self.counts)


def workload(e):
    if e == 64:
        return trace.transfer.CASES[6], trace.transfer.plans(6)
    if e != 128:
        raise ValueError("Expected E64 or E128")
    shape, nv, mx = base.grid.registered(3)
    assert tuple(shape) == (128, 256, 4, 768, 128)
    return shape, {
        "nv": replace(
            nv, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
        ),
        "mx": mx,
    }


def build(key, plans, work, ref):
    schedule = Schedule(key)
    with (
        config.patch(post_grad_custom_pre_pass=schedule, fx_graph_cache=False),
        patch.object(base, "RoutedWriter", trace.task.finish.Writer),
    ):
        arm = base.build("staged", plans, work, ref)
    parts = set(key.split("+"))
    assert schedule.counts["routed"] == schedule.counts["input_first"] == 1
    assert schedule.counts["pool_dy"] == int(
        bool(parts & {"tile", "row", "s64", "s256"})
    )
    assert schedule.counts["pool_hidden"] == int(bool(parts & {"hidden", "weight"}))
    return arm


def run(e, keys):
    if (
        not keys
        or keys[0] != "current"
        or len(set(keys)) != len(keys)
        or set(keys) - set(KEYS)
    ):
        raise ValueError("Start with current and choose unique pool schedules")
    shape, cfg = workload(e)
    work = base.pub.inputs(shape)
    ref = base.pub.oracle(*work)
    runs = {}
    setup = {}
    for k in keys:
        torch.manual_seed(708)
        start = time.monotonic()
        print("build", e, k, flush=True)
        runs[k] = build(k, cfg, work, ref)
        setup[k] = time.monotonic() - start
        assert runs[k].checks == runs["current"].checks
    base.verify(
        {"separate": runs["current"], **{k: runs[k] for k in keys[1:]}}, work, keys[1:]
    )
    for arm in runs.values():
        arm.opt.restore(work[0][1:3])
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    samples = {k: [] for k in runs}
    rng = random.Random(707)
    for i in range(16):
        for k in rng.sample(keys, len(keys)):
            torch.manual_seed(809 + i)
            row = base.pub.clock(runs[k], 6, traffic)
            if i >= 4:
                samples[k].append(row)
    for k, arm in runs.items():
        base.valid(arm)
        base.equal(arm, runs["current"])
        print(
            k,
            [round(1000 * median(v), 3) for v in zip(*samples[k], strict=True)],
            flush=True,
        )
    return {
        "shape": shape,
        "setup_seed": 708,
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "setup": setup,
        "ms": samples,
        "checks": {k: v.checks for k, v in runs.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("e", type=int, choices=[64, 128])
    p.add_argument("--keys", nargs="+", default=KEYS)
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(a.e, a.keys)
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
