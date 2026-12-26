"""Confirm the H128 gate schedule with dynamic weight scans inside the layer."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_publish import gate_schedule
from .compare_situ_step import dynamic, schedules


def compare(idx):
    shape, plans = schedules(idx, wide=True)
    plans["nv"] = replace(plans["nv"], grouped_scales=True, weights_first=True)
    work = inputs(shape)
    args, ids, inv, dy = work
    ref = oracle(*work)
    graphs = {}
    checks = {}
    for arm, unroll in (("mx", None), ("nv", 1), ("original", None)):
        key = "mx" if arm == "mx" else "nv"

        def fn(x, gu, down, v, key=key):
            return dynamic(key, plans[key], x, gu, down, (ids, v, inv))

        torch.compiler.reset()
        with gate_schedule(unroll):
            graphs[arm] = capture(fn, args, dy)
        ms, checks[arm] = screen(graphs[arm], ref)
        print(arm, ms, flush=True)
    for seed in (704, 705, 706):
        for name in ("original", "nv"):
            torch.manual_seed(seed)
            f, b, y, grads = graphs[name]
            f.replay()
            b.replay()
            if name == "original":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close(
                    (y, grads), graphs["original"][2:], rtol=0, atol=0
                )
    result = measure(graphs, ("mx", "nv"), 12)
    ratios, gain = speed(result["groups"])
    return dict(
        result,
        shape=shape,
        nv=asdict(plans["nv"]),
        mx=plans["mx"].to_dict(),
        gate_unroll=1,
        checks=checks,
        ratios=ratios,
        speedup=gain,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = [compare(idx) for idx in a.indices]
    a.output.write_text(json.dumps({"rows": rows}, allow_nan=False, indent=2) + "\n")
