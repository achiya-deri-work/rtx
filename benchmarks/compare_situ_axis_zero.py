"""Paired E32 zero-row ablation on the same compiled layer controls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from . import situ_axis_rng
from .compare_situ_axis_tiles import schedule
from .compare_situ_down_save import variant
from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_one_pass import config
from .situ_axis_pairs import choose


class Safe(situ_axis_rng.Direct):
    zero_safe = True


def run(idx, reverse, ordinary=False):
    shape, cfg, _, row = config(idx)
    plan = cfg.plan(rotation_size=16, square_weights=True)
    args, ids, inv, dy = inputs(shape)
    names = ["mx", "third", "serial", "safe", "corrected"]
    live = {}
    for tag in names[::-1] if reverse else names:
        torch.compiler.reset()
        if tag in ("mx", "third"):
            layer, ctx = variant(idx, tag)
        else:
            layer = choose(
                replace(plan, gate_path="fma") if tag == "corrected" else plan, "ssrng"
            )
            ctx = schedule("x64+pairss+rng")

        def fn(x, g, w, v, op=layer):
            return op(x, g, w, (ids, v, inv))

        direct = Safe if tag in ("safe", "corrected") else situ_axis_rng.Direct
        with ctx, patch.object(situ_axis_rng, "Direct", direct):
            live[tag] = capture(fn, args, dy)
    result = {
        "shape": shape,
        "base": row["nv"],
        "mx": row["mx"],
        "reverse": reverse,
        "draws": {},
    }
    for seed in (875, 876, 726) if ordinary else (726, 875, 876):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
            if seed == 875:
                dy[::13] = 0
                dy[:, 7::128] = 2**-90
            if seed == 876:
                args[0][::9] = 0
                dy[::11] = 0
        ref = oracle(args, ids, inv, dy)
        times = {}
        for tag in names:
            torch.manual_seed(715)
            ts, _ = screen(live[tag], ref)
            times[tag] = [t * 1000 for t in ts]
            if tag == "mx":
                continue
            torch.manual_seed(seed)
            f, b, y, grads = live[tag]
            f.replay()
            b.replay()
            if tag == "third":
                base = (y, *grads)
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close((y, *grads), base, rtol=0, atol=0)
        print(
            idx,
            seed,
            {k: [round(t, 2) for t in v] for k, v in times.items()},
            flush=True,
        )
        result["draws"][seed] = times
    result["timing_seed"] = seed
    result["pairs"] = {}
    for arm in ("mx", "serial") if reverse else ("serial", "mx"):
        timing = measure({"mx": live[arm], "nv": live["corrected"]}, ("mx", "nv"), 12)
        ratios, gain = speed(timing["groups"])
        result["pairs"][arm] = dict(**timing, ratios=ratios, speedup=gain)
        print("pair", idx, arm, gain, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--ordinary", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for idx in (0,) if a.ordinary else (0, 5):
            rows.append(run(idx, a.reverse, a.ordinary))
            a.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
