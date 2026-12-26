"""Measure the interaction of the full dW grid and fused peaks on E36 QKV."""

import argparse
import json
from pathlib import Path

import torch

from rtx.experimental_eden_projection import eden_projection

from .compare_eden_bank_projections import capture, measure, speed, verify
from .tune_eden_bank_projections import qualify


def run(cache, reverse):
    if cache.exists():
        raise ValueError("Use fresh cache")
    row = qualify(cache, 2304, False)
    attempts = []
    for line in (cache / "observations.jsonl").read_text().splitlines():
        r = json.loads(line)
        attempts.append(
            {
                "plan": r["config"],
                **{
                    k: r["outcome"].get(k)
                    for k in ("status", "median_ms", "compile_ms", "error")
                },
            }
        )
    torch.manual_seed(721)
    x = torch.randn(7680, 768, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(2304, 768, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(7680, 2304, device="cuda").mul_(0.01).bfloat16()

    def compiled(fused):
        def layer(a, b):
            return eden_projection(
                a,
                b,
                packing="fixed",
                k128=True,
                joint_dy=True,
                join=True,
                fused_peaks=fused,
            )

        return capture(layer, (x, w), dy)

    graphs = {
        k: compiled(k == "fused")
        for k in (("fused", "prior") if reverse else ("prior", "fused"))
    }
    errors = verify([graphs["prior"], graphs["fused"]])
    if errors[-1] != [0.0, 0.0]:
        raise ValueError("Different gradients")
    timings = measure(graphs, ("prior", "fused"), 12)
    ratios, gain = speed(
        [
            [["mx" if k == "prior" else "nv", *t] for k, *t in g]
            for g in timings["groups"]
        ]
    )
    return {
        "trial": row,
        "attempts": attempts,
        "reverse": reverse,
        "gradient_errors": errors,
        "ratios": ratios,
        "speedup": gain,
        **timings,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Expected fresh path")
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.cache, a.reverse)
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(result["speedup"])
