"""Inspect independent projection schedules, including cache reload and RNG."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.autotune.eden_projection import tune_direct_projection


def check(cache, shape, budget):
    m, d, n = shape
    x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * 0.02
    state = torch.cuda.get_rng_state()
    kw = {"max_trials": budget, "output_dir": cache}
    cold = tune_direct_projection(x, w, **kw)
    hot = tune_direct_projection(x, w, **kw)
    assert torch.equal(torch.cuda.get_rng_state(), state)
    assert hot.config == cold.config and hot.evaluated_trials == 0
    assert hot.tuning_evidence["qualification_trials"] == 0
    return {
        "shape": shape,
        "budget": budget,
        "selected": asdict(cold.config),
        "trials": cold.evaluated_trials,
        "ms": cold.median_ms,
        "evidence": cold.tuning_evidence,
        "cold_s": cold.elapsed_s,
        "hot_s": hot.elapsed_s,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--budget", type=int, default=8)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    cache = a.out.with_suffix(".trials")
    cache.mkdir()
    torch.manual_seed(733)
    results = []
    for shape in [(4096, 512, 512), (4096, 512, 1536), (8192, 768, 768)]:
        row = check(cache, shape, a.budget)
        print(row, flush=True)
        results.append(row)
        a.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
