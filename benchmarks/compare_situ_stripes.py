"""Held-out 16-row stripes vs prior frozen H128 schedules and packed MXFP8."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import rtx
from rtx._frozen_situ import FrozenMX, FrozenNV, _plans
from rtx.autotune.frozen_situ import select_plan
from rtx.models.decoder import situ_glu

from .compare_situ_inference import capture, measure
from .compare_situ_mx import inputs, mx_experts

DIRECT_SHAPES = (
    (36, 32, 6, 768, 128),
    (36, 16, 6, 768, 128),
    (32, 24, 4, 512, 128),
    (64, 40, 8, 1024, 128),
    (128, 7, 4, 768, 128),
)
SHAPES = (
    (128, 32, 4, 768, 128),
    (32, 32, 4, 512, 128),
    (36, 32, 6, 768, 128),
    (64, 32, 8, 1024, 128),
    (128, 48, 4, 768, 128),
    (32, 48, 4, 512, 128),
)


def screen(graphs):
    trials = {key: [] for key in graphs}
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(8):
        for key in reversed(graphs) if i % 2 else graphs:
            g = graphs[key][0]
            for _ in range(8):
                g.replay()
            a.record()
            for _ in range(32):
                g.replay()
            b.record()
            b.synchronize()
            trials[key].append(a.elapsed_time(b) * 1000 / 32)
    return trials


def pair(control, candidate, reverse):
    keys = "BA" if reverse else "AB"
    item = measure({keys[0]: control, keys[1]: candidate}, 32)
    ratios = [median(g[keys[0]]) / median(g[keys[1]]) for g in item["groups"]]
    return {
        "control": keys[0],
        "ratios": ratios,
        "median": median(ratios),
        "ms": item["ms"],
        "groups": item["groups"],
    }


@torch.inference_mode()
def compare(shape, reverse, *, direct=False):
    (x, g, w, v), ids, inv, _ = inputs(shape)
    args = x, ids, v, inv
    bank = FrozenNV(g, w, square_weights=True)
    plans = _plans(x, ids, inv)
    if not direct:
        plans = tuple(p for p in plans if p.gate != "short_direct")
    candidate = "short_direct" if direct else "short_wide"
    policy = rtx.AutotunePolicy(
        max_trials=len(plans), max_seconds=90, samples=9, calls_per_sample=32
    ).for_pass()

    def tune():
        start = perf_counter()
        winner = select_plan(bank, args, plans, 0, policy, folder)
        torch.cuda.synchronize()
        return winner.gate, perf_counter() - start

    with tempfile.TemporaryDirectory() as folder:
        winner, tune_s = tune()
        before = {p: p.read_bytes() for p in Path(folder).rglob("*.jsonl")}
        reload, reload_s = tune()
        if (
            not before
            or winner != reload
            or before != {p: p.read_bytes() for p in Path(folder).rglob("*.jsonl")}
        ):
            raise AssertionError("Expected a persisted plan with no new trials")
    graphs = {}
    models = {p.gate: (bank, (*args, p)) for p in plans}
    for i in range(2):
        models[f"mx{i}"] = FrozenMX(g, w, mx_experts(i, shape[1])), args
    for name in reversed(models) if reverse else models:
        model, params = models[name]
        graphs[name] = capture(model, params)
    errors = {key: [] for key in graphs}
    for seed in (745, 746, 747):
        torch.manual_seed(seed)
        x.normal_()
        v.copy_(torch.rand_like(v))
        z = situ_glu(*(x.float()[ids] @ g.float().mT).chunk(2, -1), 4.0, 25.0)
        ref = ((z @ w.float().mT) * v[..., None]).flatten(0, 1)[inv].sum(1)
        for graph, _ in graphs.values():
            graph.replay()
        for key, (_, y) in graphs.items():
            if not key.startswith("mx"):
                torch.testing.assert_close(y, graphs["tma"][1], atol=0, rtol=0)
            err = float((y - ref).norm() / ref.norm())
            if not err < (0.15 if key.startswith("mx") else 0.55):
                raise AssertionError((key, err))
            errors[key].append(err)
    trials = screen(graphs)
    prior = (
        [p.gate for p in plans if p.gate != candidate]
        if direct
        else ("tma", "register", "pingpong")
    )
    old = min(prior, key=lambda k: median(trials[k]))
    mx = min(("mx0", "mx1"), key=lambda k: median(trials[k]))
    new = graphs[candidate][0]
    controls = {"mx": mx, "prior": old}
    pairs = {}
    for name in reversed(controls) if reverse else controls:
        pairs[name] = pair(graphs[controls[name]][0], new, reverse)
    for graph, y in graphs.values():
        graph.replay()
    torch.testing.assert_close(graphs[candidate][1], graphs["tma"][1], atol=0, rtol=0)
    print(
        shape,
        winner,
        old,
        mx,
        {k: round(t["median"], 4) for k, t in pairs.items()},
        flush=True,
    )
    return {
        "shape": shape,
        "candidate": candidate,
        "tokens": len(x),
        "trials_us": trials,
        "tuner": winner,
        "tune_s": tune_s,
        "reload_s": reload_s,
        "errors": errors,
        "controls": controls,
        "pairs": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--direct", action="store_true")
    args = p.parse_args()
    report = {
        "device": str(torch.cuda.get_device_properties(0)),
        "torch": str(torch.__version__),
        "reverse": args.reverse,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in DIRECT_SHAPES if args.direct else SHAPES:
            torch.compiler.reset()
            report["rows"].append(compare(shape, args.reverse, direct=args.direct))
            args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
