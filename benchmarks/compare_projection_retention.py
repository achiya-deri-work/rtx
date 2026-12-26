"""Isolate moving backward column preparation into the D512 O forward."""

import argparse
import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch

from rtx.autotune.eden_projection import tune_direct_projection
from rtx.experimental_direct_projection import direct_projection

from .compare_eden_pack import validate
from .compare_situ_mx import capture, measure, speed


def compare(a, b, reverse):
    labels = ("mx", "nv")[::-1] if reverse else ("mx", "nv")
    measured = measure({"mx": a, "nv": b}, labels, 12)
    ratios, summary = speed(measured["groups"])
    # Both arms are NVFP4. Use the common timing utility's labels only internally.
    names = {"mx": "control", "nv": "candidate"}
    measured["ms"] = {names[k]: v for k, v in measured["ms"].items()}
    measured["groups"] = [
        [(names[k], *vals) for k, *vals in g] for g in measured["groups"]
    ]
    print("control / candidate", summary, flush=True)
    return {**measured, "ratios": ratios, "speed": summary}


def run(cache, reverse):
    torch.manual_seed(732)
    x, w, dy = [
        torch.randn(rows, 512, device="cuda").mul_(std).bfloat16()
        for rows, std in ((4096, 1.0), (512, 0.02), (4096, 0.01))
    ]
    args = x.requires_grad_(), w.requires_grad_()
    forwards = {}
    for prepack in (True, False) if reverse else (False, True):
        result = tune_direct_projection(
            *args, output_dir=cache, prepack=prepack, objective="forward"
        )
        forwards[prepack] = result.config.fwd
    bw = tune_direct_projection(
        *args, output_dir=cache, prepack=False, fixed_fwd=forwards[False]
    ).config
    print("Forward tiles", forwards, "backward", bw, flush=True)
    candidates = {}
    for label, dx in (
        ("plain", "plain"),
        ("coop", bw.dx if bw.dx.startswith("coop") else "coop_4"),
    ):
        for save, fwd in forwards.items():
            candidates[label + str(int(save))] = replace(
                bw, prepack=save, fwd=fwd, dx=dx
            )
    graphs = {}
    for name in sorted(candidates, reverse=reverse):
        torch.compiler.reset()
        fn = partial(direct_projection, **asdict(candidates[name]))
        graphs[name] = capture(fn, args, dy)
    checked = {
        k: validate(graphs["plain0"], v, x, w, dy)
        for k, v in graphs.items()
        if k != "plain0"
    }
    pairs = {}
    tests = [
        ("plain0", "plain1"),
        ("coop0", "coop1"),
        ("plain0", "coop0"),
        ("plain1", "coop1"),
    ]
    for a, b in tests[::-1] if reverse else tests:
        print(a, b, flush=True)
        pairs[a + "_" + b] = compare(graphs[a], graphs[b], reverse)
    rows = [
        json.loads(l) for l in (cache / "observations.jsonl").read_text().splitlines()
    ]
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "shape": [4096, 512, 512],
        "tuning": [
            {
                "config": r["config"],
                "outcome": r["outcome"],
                "context_id": r["context_id"],
            }
            for r in rows
        ],
        "plans": {k: asdict(v) for k, v in candidates.items()},
        "pinned": asdict(bw),
        "checked_seeds": checked,
        "pairs": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    cache = a.dest.with_suffix(".tuning")
    cache.mkdir()
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(
            json.dumps(run(cache, a.reverse), indent=2, allow_nan=False) + "\n"
        )
