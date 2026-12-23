"""Cold prefix comparison. Use a fresh interpreter and private caches per arm."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .acquisition_cohort import case_for
from .search_holdout import search
from .search_learning import EXPERT, MLP, ROUTE

# One task per reserved architecture. Cross over the first arm on each board.
BOARDS = ((48, 53, 58, 51, 56, 55), (50, 59, 54, 49, 52, 57))
BUDGET = {MLP: 16.0, EXPERT: 18.0, ROUTE: 25.0}


def family(model):
    if not any(model in ids for ids in BOARDS):
        raise ValueError("expected a reserved architecture")
    return MLP if model % 2 == 0 else ROUTE if model % 4 == 1 else EXPERT


def run(root, model, arm):
    import torch

    entry = json.loads((root / "plan.json").read_text())["models"][model]
    if entry["index"] != model or entry["split"] != "test":
        raise ValueError("expected test architecture")
    out = root / f"{model}-{arm}"
    out.mkdir(exist_ok=False)
    for k in (
        "RTX_CUTE_OBJECT_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "CUDA_CACHE_PATH",
    ):
        os.environ[k] = str(out / k)
    with torch.cuda.stream(torch.cuda.Stream()):
        case = case_for(entry, family(model))
        if arm == "compare":
            runs = [
                json.loads((root / f"{model}-{a}" / "result.json").read_text())
                for a in ("current", "quality")
            ]
            from .quality_replay import compare

            compare(case, runs, BUDGET[case["family"]], out)
            return
        args = SimpleNamespace(
            arm=arm,
            seconds=90.0,
            fixed_trials=32,
            workers="auto",
            depth=5,
            preview="basic",
            trace=True,
        )
        search(case, args, root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=int)
    parser.add_argument("arm", choices=("current", "quality", "compare"))
    args = parser.parse_args()
    run(args.root.resolve(), args.model, args.arm)
