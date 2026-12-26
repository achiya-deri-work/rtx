"""Qualify first-hit and cache-selected E36 projections against a fixed MXFP8 control."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from rtx.autotune.eden_projection import tune_eden_projection
from rtx.experimental_eden_projection import eden_projection
from rtx.fp8 import MXFP8Problem

from .compare_eden_bank_projections import capture, measure, schedule, speed, verify


def qualify(cache, n, reload):
    torch.manual_seed(721)
    m, d = 7680, 768
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    state = torch.cuda.get_rng_state()

    def select():
        return tune_eden_projection(
            x, w, packing="fixed", output_dir=cache, max_trials=8
        )

    start = perf_counter()
    first = select()
    elapsed = perf_counter() - start
    second = select()
    if (
        (first.session_id == "cache") != reload
        or second.session_id != "cache"
        or second.evaluated_trials != 0
        or first.config != second.config
        or not torch.equal(state, torch.cuda.get_rng_state())
    ):
        raise ValueError("Selection changed config, draws or cache state")
    cfg = asdict(first.config)
    row = {
        "shape": [m, d, n],
        "plan": cfg,
        "seconds": elapsed,
        "trials": first.evaluated_trials,
        "context": first.context_id,
        "ms": first.median_ms,
    }
    print(row, flush=True)
    if reload:
        problem = MXFP8Problem(m, n, d)

        def chosen(a, b):
            return eden_projection(a, b, packing="fixed", **cfg)

        baseline = capture(schedule("nv", 0, problem)[0], (x, w), dy)
        nv = capture(chosen, (x, w), dy)
        mx = capture(schedule("mx", 1, problem)[0], (x, w), dy)
        row["gradient_errors"] = verify([baseline, nv])
        if row["gradient_errors"][-1] != [0.0, 0.0]:
            raise ValueError("Nonidentical gradients")
        timings = measure({"mx": mx, "nv": nv}, ("mx", "nv"), 12)
        ratios, gain = speed(timings["groups"])
        row.update(**timings, ratios=ratios, speedup=gain)
        print(gain, flush=True)
    return row


def run(cache, reverse, reload):
    path = cache / "observations.jsonl"
    if path.exists() != reload:
        raise ValueError("Wrong cache")
    rows = []
    for n in (768, 2304) if reverse != reload else (2304, 768):
        torch.compiler.reset()
        rows.append(qualify(cache, n, reload))
    trials = []
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        outcome = rec["outcome"]
        trials.append(
            {
                "context": rec["context_id"],
                "plan": rec["config"],
                **{
                    k: outcome.get(k)
                    for k in ("status", "median_ms", "compile_ms", "error")
                },
            }
        )
    return {
        "rows": rows,
        "trials": trials,
        "reverse": reverse,
        "reload": reload,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(a.cache, a.reverse, a.reload)
    a.output.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
