"""Measure what a producer could spend on supplying projection operands.

Only fresh vs MX is a complete comparison. The remaining graph captures
receive packed X, W, or both from outside the interval to estimate headroom.
All training graphs retain the original BF16 sources and run the same backward
for a given precision. No programmatic wait when both inputs are provided.
"""

import argparse
import json
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.configs.projection_pipeline import Pipeline
from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.fp4 import _packed_fp4_view
from rtx.fp8 import MXFP8Problem
from rtx.kernels import projection_pipeline as pipe

from .compare_situ_backward import ORDERS, capture
from .compare_situ_mx import screen, speed
from .tune_eden_projection import plan

NAMES = ("fresh", "w", "x", "xw")


def capture_supply(name, op, x, w, dy, ready):
    calls = []

    def dispatch(p, cfg, a, b, qx, sx, qw, sw, f):
        assert x.data_ptr() == a.data_ptr() and w.data_ptr() == b.data_ptr()
        rows = 0 if "x" in name else p.m
        cols = 0 if "w" in name else p.n
        if not rows:
            qx, sx = ready[:2]
        if not cols:
            qw, sw = ready[2:4]
        wait = bool(rows + cols)
        if not wait:
            f = ready[-1]
        fn = pipe.compile_product(p, replace(cfg, pdl=int(wait)), a.device.index)
        out = a.new_empty(p.m, p.n)
        if torch.cuda.is_current_stream_capturing():
            calls.append([rows, cols])
        if wait:
            pipe.launch(
                pipe.Pack(512, True, 8, True), rows, cols, a, b, f, qx, sx, qw, sw
            )
        fn(
            _packed_fp4_view(qx),
            _packed_fp4_view(qw),
            sx.view(-1, 4, 1024),
            sw.view(-1, 4, 1024),
            out,
            f,
        )
        return out

    with patch.object(pipe, "run", dispatch):
        result = capture(op, (x, w), dy)
    assert calls == [{"x": [0, 512], "w": [4096, 0], "xw": [0, 0]}[name]], calls
    return result


def check(arms, x, w, dy, ready, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        x.normal_()
        w.normal_(std=0.02)
        dy.normal_(std=0.01)
        pipe.launch(
            pipe.Pack(512, True, 8, False), 4096, 512, x, w, ready[-1], *ready[:4]
        )
    state = torch.cuda.get_rng_state()
    for label in NAMES:
        f, b, y, grad = arms[label]
        torch.cuda.set_rng_state(state)
        f.replay()
        b.replay()
        if label == "fresh":
            expected = torch.cuda.get_rng_state()
            assert not torch.equal(state, expected)
        else:
            assert torch.equal(expected, torch.cuda.get_rng_state())
            for actual, ref in zip(
                (y, *grad), (arms["fresh"][2], *arms["fresh"][3]), strict=True
            ):
                assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)), (
                    label,
                    seed,
                )


def time_pairs(arms, reverse):
    trials = {n: [] for n in NAMES}
    reps = 12
    events = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
        for _ in range(reps)
    ]
    for i, order in enumerate(("AB" * 4, *ORDERS)):
        if i > 1:
            time.sleep(4)
        for records in trials.values():
            records.append([])
        for slot, letter in enumerate(order):
            offset = (slot + i) % len(NAMES)
            names = NAMES[offset:] + NAMES[:offset]
            if reverse ^ (i in (2, 3)):
                names = names[::-1]
            for n in names:
                control = (letter == "A") ^ reverse
                f, b, _, _ = arms["mx" if control else n]
                for start, mid, end in events:
                    start.record()
                    f.replay()
                    mid.record()
                    b.replay()
                    end.record()
                events[-1][-1].synchronize()
                trials[n][-1].append(
                    [
                        "mx" if control else "nv",
                        *[
                            sum(row[u].elapsed_time(row[v]) for row in events)
                            * 1000
                            / reps
                            for u, v in ((0, 1), (1, 2), (0, 2))
                        ],
                    ]
                )
    results = {}
    for name, (_, *groups) in trials.items():
        ratios, summary = speed(groups)
        us = {
            k: [median(r[i] for g in groups for r in g if r[0] == k) for i in (1, 2, 3)]
            for k in ("mx", "nv")
        }
        margin = [
            median(r[1] for r in g if r[0] == "mx") / 1.35
            - median(r[1] for r in g if r[0] == "nv")
            for g in groups
        ]
        print(name, us, summary, margin, flush=True)
        results[name] = {
            "us": us,
            "groups": groups,
            "ratios": ratios,
            "speed": summary,
            "budget_us": margin,
        }
    return results


def run(reverse):
    torch.manual_seed(789)
    x, w, dy = [
        torch.randn(rows, 512, device="cuda").mul_(s).bfloat16()
        for rows, s in ((4096, 1), (512, 0.02), (4096, 0.01))
    ]
    ready = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
    pipe.launch(pipe.Pack(512, True, 8, False), 4096, 512, x, w, ready[-1], *ready[:4])
    x.requires_grad_()
    w.requires_grad_()
    mx, mc = plan("mx", 1, MXFP8Problem(4096, 512, 512))
    cfg = {
        "fwd": Pipeline(stages=2, unroll=3, stripe=1 if reverse else 2).key,
        "dx": "coop_3",
        "dw": "64x64",
        "parallel": "dw_first",
        "prepack": False,
    }
    nv = partial(direct_projection, **cfg)
    arms = {}
    for name in ("mx", *NAMES)[:: -1 if reverse else 1]:
        torch.compiler.reset()
        if name in ("mx", "fresh"):
            arms[name] = capture(mx if name == "mx" else nv, (x, w), dy)
        else:
            arms[name] = capture_supply(name, nv, x, w, dy, ready)
    for seed in (711, 712, 713):
        check(arms, x, w, dy, ready, seed)
    with torch.no_grad():
        refs = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    scores = {n: screen(g, refs)[1] for n, g in arms.items()}
    results = time_pairs(arms, reverse)
    check(arms, x, w, dy, ready, 714)
    return {
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "mx": mc,
        "nv": cfg,
        "seeds": [711, 712, 713, 714],
        "reverse": reverse,
        "orders": ORDERS,
        "gap": 4,
        "replays": 12,
        "scores": scores,
        "pairs": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.reverse)
        with a.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
