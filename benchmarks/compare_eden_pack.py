"""Paired compiled QKV and O trials with the experimental fixed 4/6 pack."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from rtx.fp8 import MXFP8Problem
from rtx.kernels import eden_projection as kernels

from .compare_situ_mx import capture, measure, screen, speed
from .probe_eden_pack import FastPack
from .score_nvfp4_goal import score
from .tune_eden_projection import plan


def choose_pack(doc, shape):
    # Probe reports M,N,K. Projection comparisons use M,D,N.
    m, d, n = shape
    (row,) = [r for r in doc["rows"] if tuple(r["shape"]) == (m, n, d)]
    timings = row["us"]
    required = {"base", "rcp", "bf", "scale"}
    if set(timings) != required or any(
        len(v) != 16 or not all(0 < t < float("inf") for t in v)
        for v in timings.values()
    ):
        raise ValueError("Incomplete GPU packing screen")
    return min(("scale", "rcp", "bf"), key=lambda k: median(timings[k]))


def validate(old, candidate, x, w, dy):
    """Use new inputs on both captured graphs and match the complete RNG state."""
    seeds = (711, 712, 713)
    for seed in seeds:
        torch.manual_seed(seed)
        with torch.no_grad():
            x.normal_()
            w.normal_(std=0.02)
            dy.normal_(std=0.01)
        start = torch.cuda.get_rng_state()
        for graph in (old, candidate):
            torch.cuda.set_rng_state(start)
            graph[0].replay()
            graph[1].replay()
            if graph is old:
                expected = torch.cuda.get_rng_state()
            elif not torch.equal(expected, torch.cuda.get_rng_state()):
                raise ValueError("Changed RNG consumption")
        for a, b in zip((old[2], *old[3]), (candidate[2], *candidate[3]), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        if torch.equal(start, expected):
            raise ValueError("Training replay consumed no rounding draws")
    return seeds


def paired(control, new):
    pair = measure({"mx": control, "nv": new}, ("mx", "nv"), 12)
    ratios, sp = speed(pair["groups"])
    return {"ratios": ratios, "speedup": sp, **pair}


def compare(shape, variant):
    m, d, n = shape
    torch.manual_seed(721)
    x = torch.randn((m, d), device="cuda").bfloat16().requires_grad_()
    w = torch.randn((n, d), device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn((m, n), device="cuda").mul_(0.01).bfloat16()
    refs = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    problem = MXFP8Problem(m, n, d)
    captured = {"mx": [], "nv": []}
    trials = {"mx": [], "nv": []}
    factory_calls = []

    def pack(width, fixed):
        if width != d or not fixed:
            raise ValueError("Unexpected pack")
        factory_calls.append(width)
        return FastPack(width, fixed, variant)

    order = []
    for i in range(4):
        for arm in ("mx", "nv") if i % 2 == 0 else ("nv", "mx"):
            order.append((arm, i))
            fn, cfg = plan(arm, i, problem, peaks=True)
            start = perf_counter()
            if arm == "nv":
                before = len(factory_calls)
                with patch.object(kernels, "PairPack", pack):
                    g = capture(fn, (x, w), dy)
                if len(factory_calls) <= before:
                    raise ValueError("Did not capture the candidate")
            else:
                g = capture(fn, (x, w), dy)
            torch.cuda.synchronize()
            captured[arm].append(g)
            trials[arm].append(
                {"config": cfg, "capture_seconds": perf_counter() - start, "ms": []}
            )
    for arm, i in order + order[::-1]:
        torch.manual_seed(631)
        ms, err = screen(captured[arm][i], refs)
        trials[arm][i]["ms"].append(ms)
        trials[arm][i]["cosine_rel_l2"] = err
    selected = {
        a: min(range(4), key=lambda i: sum(t[2] for t in trials[a][i]["ms"]))
        for a in captured
    }
    mx, nv = (captured[a][selected[a]] for a in ("mx", "nv"))
    fn, _ = plan("nv", selected["nv"], problem, peaks=True)
    base = capture(fn, (x, w), dy)
    screen(base, refs)
    validate(base, nv, x, w, dy)
    same_schedule = paired(base, nv)
    # Rename the labels for the NVFP4 ablation so they can never be
    # confused with MXFP8 controls in the primary scorecard.
    names = {"mx": "original", "nv": "candidate"}
    same_schedule["ms"] = {names[k]: v for k, v in same_schedule["ms"].items()}
    same_schedule["groups"] = [
        [(names[k], *ts) for k, *ts in g] for g in same_schedule["groups"]
    ]
    row = {
        "shape": shape,
        "variant": variant,
        "trials": trials,
        "selected": selected,
        "exact_seeds": [711, 712, 713],
        "factory_calls": len(factory_calls),
        "within_nv": same_schedule,
        **paired(mx, nv),
    }
    row["scorecard"] = list(score("projpack", row))
    print(
        shape, variant, selected, same_schedule["speedup"], row["speedup"], flush=True
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    probe = json.loads(a.probe.read_text())
    if (probe["gpu"], probe["torch"]) != (
        torch.cuda.get_device_name(),
        str(torch.__version__),
    ):
        raise ValueError("Packing screen belongs to a different device or stack")
    doc = {"gpu": probe["gpu"], "torch": probe["torch"], "rows": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for index in a.indices:
            m, n, d = probe["rows"][index]["shape"]
            shape = (m, d, n)
            torch.compiler.reset()
            doc["rows"].append(compare(shape, choose_pack(probe, shape)))
            a.output.write_text(json.dumps(doc, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
