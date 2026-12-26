"""Replay H128 schedules from BalancedMoE in the E36 training study."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

import rtx
from rtx.experimental_situ_eden import SiTUSchedule
from rtx.experimental_situ_moe import SiTUExpertSchedule

from . import eden_sparse
from .eden_banks import identity, settings
from .eden_matrix import make_ids
from .run_eden_matrix import match
from .train_eden_projection import run


def select(root, reload):
    torch.manual_seed(812)
    budget = rtx.AutotunePolicy.preset("quick", max_trials=8, max_seconds=120)
    cache = root / "cache"
    log = cache / "observations.jsonl"
    if log.exists() != reload:
        raise ValueError(
            "Use a new cache for cold selection and the same path for replay"
        )
    old = log.read_bytes() if reload else b""
    x = torch.randn(7680, 768, device="cuda", dtype=torch.bfloat16)
    model = rtx.BalancedMoE(
        768,
        36,
        128,
        top_k=6,
        shared_hidden_features=768,
        backend="nvfp4_situ_eden",
        autotune="off",
        device="cuda",
        situ_rotation_size=16,
        situ_shared_rotation_size=16,
        situ_square_weights=True,
        situ_route_gradient="hidden",
        situ_fixed_weight_scale=True,
    )
    torch.nn.init.normal_(model.router.projection_weight, std=0.02)
    state = torch.cuda.get_rng_state()
    model.autotune_(x, output_dir=cache, tuning_policy=budget)
    routed = model.autotune_experts_(x, output_dir=cache, tuning_policy=budget)
    (shared,) = model._situ_shared_plans.values()
    if routed.session_id != "cache" or routed.evaluated_trials:
        raise ValueError("No reusable routed winner")
    if not torch.equal(state, torch.cuda.get_rng_state()):
        raise ValueError("Training RNG consumed during selection")
    if reload and old != log.read_bytes():
        raise ValueError("Unexpected new evaluations")
    trials = [json.loads(line) for line in log.read_text().splitlines()]
    if len({t["context_id"] for t in trials}) != 2:
        raise ValueError("Expected routed and shared contexts")
    return {
        "source": identity(),
        "routed": asdict(routed.config),
        "shared": asdict(shared),
        "trials": [
            {
                "family": "routed"
                if t["context_id"] == routed.context_id
                else "shared",
                "config": t["config"],
                "status": t["outcome"]["status"],
                "ms": t["outcome"]["median_ms"],
            }
            for t in trials
        ],
    }


def train(root, opt, tokens, seed, plans):
    ids = make_ids(settings(root, opt, "constant", 600), tokens, False)
    order = ("reference", "selected")
    for name in order if seed % 2 else order[::-1]:
        torch.compiler.reset()
        args = settings(root, opt, "constant", 600)
        args.output = root / name
        args.output.mkdir(exist_ok=True)
        if (args.output / f"fixed-{seed}.json").exists():
            raise FileExistsError(f"Already ran {name} on seed {seed}")
        shared = eden_sparse.SHARED_SCHEDULE
        if name == "selected":
            shared = SiTUSchedule(**plans["shared"])
            args.bank["plan"] = plans["routed"]
        # Keep the study's packed Parameters, exact optimizer and parameter
        # order. Only its two schedules change.
        with patch.object(eden_sparse, "SHARED_SCHEDULE", shared):
            run(args, seed, ids)
    if identity() != plans["source"]:
        raise ValueError("Recipe changed during replay")
    rows = verify(root, opt, seed, plans)
    print("MATCHED", opt, [row["records"][-1]["native"] for row in rows])


def verify(root, opt, seed, plans):
    rows = []
    for name in ("reference", "selected"):
        args = settings(root, opt, "constant", 600)
        args.output = root / name
        shared = eden_sparse.SHARED_SCHEDULE
        if name == "selected":
            shared = SiTUSchedule(**plans["shared"])
            args.bank["plan"] = plans["routed"]
        row = json.loads((args.output / f"fixed-{seed}.json").read_text())
        if row["seed"] != seed or row["optimizer"] != (
            "AdamW" if opt == "adamw" else "Muon+AdamW"
        ):
            raise ValueError("Wrong seed or optimizer")
        experts = row["experts"].copy()
        if (
            not experts["nv_fixed_weight_scale"]
            or not experts["nv_square_weights"]
            or experts["nv_rotation"] != 16
            or experts["nv_route_gradient"] != "hidden"
            or row["model_spec"] != args.model_spec
            or row["projections"] != "fixed"
            or row["train_hash"] == row["validation_hash"]
        ):
            raise ValueError("Changed training recipe or data split")
        # E36 predates the three optional parallel packing schedules.
        saved_shared = experts.pop("nv_shared")
        for opt_name in ("gu_parallel", "joint_pack", "down_parallel"):
            saved_shared.setdefault(opt_name, "")
        if saved_shared != asdict(shared) or experts.pop("nv_schedule") != asdict(
            SiTUExpertSchedule(**args.bank["plan"])
        ):
            raise ValueError("Wrong training plans")
        if [r["step"] for r in row["records"]] != list(range(0, 601, 100)):
            raise ValueError("Missing checkpoints")
        for r in row["records"]:
            if not math.isfinite(r.get("grad_norm_max", 0)) or not all(
                math.isfinite(r[k]["loss"]) and 0 <= r[k]["accuracy"] <= 1
                for k in ("native", "common")
            ):
                raise ValueError("Invalid training output")
        rows.append(dict(row, experts=experts))
    match(rows)
    for key in (
        "optim_recipe",
        "recipe_id",
        "model_spec",
        "optimizer",
        "seed",
        "projections",
    ):
        if rows[0][key] != rows[1][key]:
            raise ValueError(f"Changed {key}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--opt", choices=("adamw", "muon"))
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    p.add_argument("--seed", type=int, nargs="+", default=[711])
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = args.root / "selection.json"
    plans = select(args.root, args.opt is not None)
    if args.opt is None:
        with path.open("x") as f:
            json.dump(plans, f, indent=2, allow_nan=False)
        print(
            "SELECTED",
            len(plans["trials"]),
            plans["routed"]["overlap_scan"],
            plans["shared"]["adjoint_path"],
        )
    else:
        if plans != json.loads(path.read_text()):
            raise ValueError("Fresh process changed the selection")
        for seed in args.seed:
            train(args.root, args.opt, args.tokens, seed, plans)


if __name__ == "__main__":
    main()
