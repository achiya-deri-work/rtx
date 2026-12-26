"""Cross weight layout, panel order and gate configuration on H128."""

import argparse
import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_situ_moe as moe

from . import compare_situ_deferred
from .compare_situ_deferred import Deferred
from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic, schedules
from .probe_situ_deferred import deferred


def run(idx, fixed, depth):
    shape, plans = schedules(idx, wide=True)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    base = replace(plans["nv"], grouped_scales=True)

    def mx(x, gu, w, v):
        return dynamic("mx", plans["mx"], x, gu, w, (ids, v, inv))

    mx_graph = capture(mx, args, dy)
    mx_ms, checks = screen(mx_graph, ref)
    print(idx, "mx", mx_ms, flush=True)
    trials = []
    best = 1e9
    first = None
    winner = None
    selected = None
    for n in [0, 16]:
        for gate, panel, early in [
            (base.gate, base.down_panel, base.weights_first),
            ("tma", base.down_panel, not base.weights_first),
            ("pingpong", base.down_panel, base.weights_first),
            ("tma", 256, True),
            ("tma", 0, True),
            ("tma", 128, True),
        ][:depth]:
            plan = replace(base, gate=gate, down_panel=panel, weights_first=early)

            def op(x, gu, w, v, plan=plan):
                return moe.situ_eden_routed_experts(
                    x,
                    gu,
                    w,
                    (ids, v, inv),
                    schedule=plan,
                    route_gradient="hidden",
                    rotation_size=16,
                    square_weights=True,
                    fixed_weight_scale=fixed,
                )

            torch.compiler.reset()
            if n:
                with (
                    patch.object(moe, "_square_weights", partial(deferred, height=n)),
                    patch.object(moe, "_SiTU", Deferred),
                ):
                    graph = capture(op, args, dy)
            else:
                graph = capture(op, args, dy)
            ms, errors = screen(graph, ref)
            if first is None:
                first = graph
            for seed in (711, 712):
                for g in (first, graph):
                    torch.manual_seed(seed)
                    g[0].replay()
                    g[1].replay()
                    if g is first:
                        state = torch.cuda.get_rng_state()
                    else:
                        assert torch.equal(state, torch.cuda.get_rng_state())
                for a, b in zip(
                    [first[2], *first[3]], [graph[2], *graph[3]], strict=True
                ):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
            print(idx, n, gate, panel, early, ms, flush=True)
            trials.append(
                {"config": asdict(plan), "height": n, "ms": ms, "checks": errors}
            )
            cost = max(ms[0] / mx_ms[0], ms[1] / mx_ms[1])
            if cost < best:
                best = cost
                winner = graph
                selected = len(trials) - 1
    pair = measure({"mx": mx_graph, "nv": winner}, ("mx", "nv"), 12)
    ratios, sp = speed(pair["groups"])
    print(idx, selected, sp, flush=True)
    return {
        "shape": shape,
        "fixed": fixed,
        "mx_config": plans["mx"].to_dict(),
        "mx_ms": mx_ms,
        "mx_checks": checks,
        "trials": trials,
        "selected": selected,
        "ratios": ratios,
        "speedup": sp,
        **pair,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--depth", type=int, default=6)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    compare_situ_deferred.ORDERED = True
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            torch.compiler.reset()
            results.append(run(i, a.fixed, a.depth))
            a.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
