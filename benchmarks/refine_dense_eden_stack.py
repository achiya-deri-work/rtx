"""Extend the same GPU 0 projection search by one trial per save policy."""

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.autotune import first_hit
from rtx.autotune.eden_projection import tune_direct_projection

from .report_dense_eden_saves import FOLDER
from .report_e32_stack import ORDERS


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    doc = json.loads((FOLDER / "adamw.json").read_bytes())["train"]
    assert str(torch.cuda.get_device_properties(0).uuid) == doc["device"]
    assert str(torch.__version__) == doc["torch"]
    gen = torch.Generator("cuda").manual_seed(776)
    opts = {"device": "cuda", "dtype": torch.bfloat16, "generator": gen}
    x = torch.randn(16, 512, 1024, **opts)
    w = torch.randn(1024, 1024, **opts) * 0.02
    rng = torch.cuda.get_rng_state()
    rows = []

    def trial(name, arm):
        cache = root / name
        shutil.copytree(FOLDER / "retry", cache)

        def tune(extend):
            return tune_direct_projection(
                x,
                w,
                output_dir=cache,
                max_trials=34 if extend else 32,
                time_budget_s=180,
                refine=extend,
            )

        start = tune(False)
        assert start.evaluated_trials == 0
        assert asdict(start.config) == doc["tuning"][1]["plan"]
        priority = first_hit._drift_retry if arm == "B" else lambda _: None
        with patch.object(first_hit, "_drift_retry", priority):
            result = tune(True)
        reload = tune(False)
        assert torch.equal(torch.cuda.get_rng_state(), rng)
        assert result.evaluated_trials == 2
        assert (
            reload.evaluated_trials
            == reload.tuning_evidence["qualification_trials"]
            == 0
        )
        assert reload.config == result.config and reload.median_ms == result.median_ms
        print(name, arm, result.elapsed_s, result.config.prepack, flush=True)
        return {
            "arm": arm,
            "seconds": result.elapsed_s,
            "reload_s": reload.elapsed_s,
            "config": asdict(result.config),
            "evidence": result.tuning_evidence,
            "trials": result.evaluated_trials,
            "raw": [
                json.loads(line)
                for line in (cache / "observations.jsonl").read_text().splitlines()[32:]
            ],
        }

    # Exercise both code paths before comparing search order with warm compilers.
    cold = [trial("first" + arm, arm) for arm in "AB"]
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        rows.extend(trial(f"{i}-{j}", arm) for j, arm in enumerate(order))
    with (root / "retry.json").open("x") as f:
        json.dump(
            {
                "device": doc["device"],
                "torch": doc["torch"],
                "cold": cold,
                "rows": rows,
            },
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
