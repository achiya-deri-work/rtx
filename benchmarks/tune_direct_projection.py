"""Check the direct training tuner on D512 and D768 in a private cache."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from rtx.autotune.eden_projection import tune_direct_projection
from rtx.experimental_direct_projection import direct_projection

from .compare_eden_forward_save import SHAPES


def run(dest, cache, hot):
    if dest.exists():
        raise FileExistsError(dest)
    rows = []
    for idx in (1, 4, 0, 3):
        m, d, n = SHAPES[idx]
        torch.manual_seed(735)
        x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * 0.02
        state = torch.cuda.get_rng_state()
        t = perf_counter()
        result = tune_direct_projection(x, w, max_trials=8, output_dir=cache)
        elapsed = perf_counter() - t
        assert result.evaluated_trials == (0 if hot else 8)
        assert torch.equal(state, torch.cuda.get_rng_state())
        config = asdict(result.config)
        assert torch.equal(direct_projection(x, w, **config), direct_projection(x, w))
        rows.append(
            {
                "shape": SHAPES[idx],
                "elapsed": elapsed,
                "trials": result.evaluated_trials,
                "config": config,
            }
        )
        print(rows[-1], flush=True)
        dest.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--hot", action="store_true")
    a = p.parse_args()
    run(a.dest, a.cache, a.hot)
