"""Replay actual progressive opening proposals against archived MLP controls."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from .search_holdout import adapter_for, replay
from .search_learning import MLP, load, write


def opening(root, index, out, cold=False):
    from rtx.autotune import mlp
    from rtx.autotune.store import InMemoryTuningStore

    from .model_autotune import effort
    from .tuning_regression import metadata, observe

    observe()
    case = next(
        s
        for s in load(root)
        if s["model"] == index
        and s["family"] == MLP
        and s["effort"] == "thorough"
        and s["device"].startswith("5090")
    )
    if cold:
        from .search_holdout import search

        args = argparse.Namespace(
            arm="current", seconds=30.0, fixed_trials=None, route_guard=False
        )
        return search(case, args, root, out)
    seed = 19381
    a = adapter_for({**case, "effort": "balanced"}, out / "cache", seed)
    candidates = mlp.mlp_structural_seeds(a, "mxfp8", "train")
    ids = []
    for preset in ("quick", "balanced", "thorough"):
        tuner = mlp.make_mlp_tuner(
            a,
            InMemoryTuningStore(),
            replace(effort(preset), seed=seed),
            candidates=candidates,
        )
        proposals = tuner.coverage_proposals
        row = [a.config_id(p.config) for p in proposals]
        if len(set(row)) != len(row) or any(a.rejection(p.config) for p in proposals):
            raise ValueError("duplicate or illegal opening")
        ids.append(row)
    if ids[0] != ids[1] or ids[1] != ids[2]:
        raise ValueError("inconsistent prefix")
    saved = case["context"]["workload"].get("backward_state") == "mxfp8"
    control = case["rows"][1 if saved else 2]
    if not saved and (
        control["config_id"] != ids[0][0]
        or proposals[1].metadata.get("opening_family") != "narrow_overlap"
    ):
        raise ValueError("missing matched eight-way control")
    target = proposals[0 if saved else 1].config
    if saved and a.config_id(target) != case["rows"][3]["config_id"]:
        raise ValueError("missed saved candidate")
    env = metadata()
    env.pop("uuid")
    write(
        out / "manifest.json",
        {
            "model": index,
            "env": env,
            "workload": case["context"]["workload"],
            "ids": ids[0],
            "control": control["config_id"],
            "seed": seed,
        },
    )
    replay(
        case,
        [
            {"cid": control["config_id"], "config": control["config"]},
            {"cid": a.config_id(target), "config": a.serialize(target)},
        ],
        seed,
        out,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--model", type=int, required=True)
    p.add_argument(
        "--cold",
        action="store_true",
        help="run a fresh balanced search instead of a paired replay",
    )
    args = p.parse_args()
    stage = "cold" if args.cold else "open"
    out = args.root / "steps" / f"{stage}{args.model}"
    out.mkdir(parents=True, exist_ok=False)
    if args.cold:
        for key in (
            "RTX_CUTE_OBJECT_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "CUDA_CACHE_PATH",
        ):
            os.environ[key] = str(out.resolve() / key)
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        opening(args.root, args.model, out, args.cold)


if __name__ == "__main__":
    main()
