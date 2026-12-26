"""Run the five-model matrix, checking controls before admitting each candidate."""

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import stdev

from .eden_matrix import ARMS, MODELS, OPTIMIZERS, SEEDS, STEPS, path, recipe_id

# Checked against the actual module parameters, including tied embeddings once.
COUNTS = {
    "dense32": (32067840, 32067840),
    "dense1024": (96768000, 96768000),
    "moe82": (81920268, 32375052),
    "moe307": (307356176, 43115024),
    "moe1b": (1004666904, 98697240),
}


def record_path(root, name, opt, arm, seed):
    """Only admit the two discovery cohorts at their original recipe and endpoints."""
    extra = Path("muon") if opt == "muon" else Path()
    if name == "dense32" and arm != "bf16":
        return root.parent / "stack" / extra / f"{arm}-{seed}.json"
    if name == "moe82":
        return root.parent / "stabilization" / "sparse" / extra / f"{arm}-{seed}.json"
    return path(root, name, opt, arm, seed)


def checked(r, name, opt, arm, seed, identity=None, *, steps=STEPS, mlp_arm=None):
    spec = MODELS[name]
    total, active = COUNTS[name]
    label = {"bf16": "bf16", "mx": "mx", "fixed": "eden"}[
        arm if mlp_arm is None else mlp_arm
    ]
    expect = {
        "params": total,
        "optimizer": "Muon+AdamW" if opt == "muon" else "AdamW",
        "seed": seed,
        "width": spec.d,
        "steps": steps,
        "batch": spec.batch,
        "seq": spec.seq,
        "prenorm": "rms",
        "qk_norm": True,
        "sink": False,
        "stack": True,
        "mlp": label + ("_sparse" if spec.experts else "") + "_situ",
        "projections": arm,
    }
    old = steps == STEPS and (name == "moe82" or (name == "dense32" and arm != "bf16"))
    if not old:
        expect.update(
            architecture=name,
            active_params=active,
            model_spec=asdict(spec),
            recipe_id=identity or recipe_id(),
        )
    for k, v in expect.items():
        if r.get(k) != v:
            raise ValueError((name, opt, arm, seed, k, r.get(k), v))
    if not old or name == "moe82":
        recipe = r["optim_recipe"]
        if (recipe["lr"], recipe["weight_decay"], recipe["betas"], recipe["clip"]) != (
            3e-4,
            0.1,
            [0.9, 0.95],
            1.0,
        ):
            raise ValueError("Optimizer settings differ")
        muon = (
            "logical_qkv_o_"
            + ("shared_routed" if spec.experts else "gate_up_down")
            + "_ns5_nesterov_0.95_match_rms_adamw"
        )
        if recipe["muon"] != (muon if opt == "muon" else None):
            raise ValueError("Muon policy mismatch")
    if spec.experts:
        bank = r["experts"]
        if tuple(
            bank[k]
            for k in (
                "count",
                "hidden",
                "shared",
                "pool",
                "capacity",
                "top_k",
                "nv_square_weights",
                "nv_rotation",
            )
        ) != (
            spec.experts,
            spec.hidden,
            spec.shared,
            spec.tokens,
            spec.tokens * 4 // spec.experts,
            4,
            spec.hidden == 128,
            16,
        ):
            raise ValueError("Unexpected expert recipe")
    if r["train_hash"] == r["validation_hash"]:
        raise ValueError("Expected held-out split")
    rows = r["records"]
    if [x["step"] for x in rows] != [0, *range(100, steps, 100), steps]:
        raise ValueError("Incomplete trajectory")
    for x in rows:
        for key in ("native", "common"):
            if not (0 < x[key]["loss"] < math.inf and 0 <= x[key]["accuracy"] <= 1):
                raise ValueError("Invalid held-out metrics")
        if arm == "bf16" and mlp_arm in (None, "bf16") and x["native"] != x["common"]:
            raise ValueError("Inconsistent BF16 control")
        if x["step"] and not (
            0 < x["train_loss"] < math.inf
            and 0 <= x["grad_norm_mean"] <= x["grad_norm_max"] < math.inf
            and x["peak_allocated"] > 0
        ):
            raise ValueError("Invalid optimizer interval")
        if x["step"] > 100 and not (0 < x["tokens_per_second"] < math.inf):
            raise ValueError("Invalid steady-state rate")
    if any(
        rows[-1][key + "_range"]["elements"] != spec.depth * 16 * spec.tokens * spec.d
        for key in ("qkv", "out")
    ):
        raise ValueError("Incomplete input range probe")
    return r


def match(runs):
    """Block mixed sampling schedules, mismatched initial state and recipe drift."""
    seen = {}
    for r in runs:
        for k in (
            "params",
            "batch",
            "seq",
            "steps",
            "train_hash",
            "tokens_hash",
            "validation_hash",
            "device",
            "torch",
            "experts",
            "nv_dense_schedule",
        ):
            if k in r and seen.setdefault(k, r[k]) != r[k]:
                raise ValueError("Mismatched " + k)
        start = r["init_hash"], r["records"][0]["common"]
        if seen.setdefault(r["seed"], start) != start:
            raise ValueError("Mismatched initialization or common readout")
    if len({r["init_hash"] for r in runs}) != len({r["seed"] for r in runs}):
        raise ValueError("Repeated seed state")


def margins(runs):
    if sorted(r["seed"] for r in runs) != list(SEEDS) or any(
        r["projections"] != "mx" for r in runs
    ):
        raise ValueError("Need all three MXFP8 controls")
    match(runs)
    values = [r["records"][-1]["native"] for r in runs]
    return {
        "loss": stdev(x["loss"] for x in values),
        "accuracy_pp": 100 * stdev(x["accuracy"] for x in values),
        "control_seeds": [r["seed"] for r in runs],
        "initializations": [r["init_hash"] for r in runs],
        "controls": values,
        "tokens_hash": runs[0]["tokens_hash"],
        "recipe_id": runs[0].get("recipe_id"),
    }


def worker_environment(name):
    """Keep one hard-routing plan per live layer on the single training stream."""
    env = os.environ.copy()
    model = MODELS[name]
    key = "RTX_ROUTING_HARD_CACHE_ENTRIES"
    if (
        model.experts
        and model.depth > 8
        and "RTX_ROUTING_RUNNER_CACHE_ENTRIES" not in env
    ):
        env.setdefault(key, str(model.depth))
    return env


def run(root, name, opt, smoke=False):
    identity = recipe_id()
    if smoke and name in ("dense32", "moe82"):
        raise ValueError("Use a new model for a smoke test")
    prior = []
    for arm in ARMS:

        def output(seed, arm=arm):
            if smoke:
                return path(root / "smoke", name, opt, arm, seed)
            return record_path(root, name, opt, arm, seed)

        seeds = SEEDS[:1] if smoke else SEEDS
        missing = [seed for seed in seeds if not output(seed).exists()]
        if any(
            output(seed)
            != path(root / ("smoke" if smoke else ""), name, opt, arm, seed)
            for seed in missing
        ):
            raise FileNotFoundError("Missing archived control")
        if missing:
            if recipe_id() != identity:
                raise ValueError("Training sources changed")
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.eden_matrix",
                str(root),
                name,
                opt,
                arm,
                "--seeds",
                *map(str, missing),
            ]
            if smoke:
                cmd.append("--smoke")
            print("RUN", name, opt, arm, missing, flush=True)
            env = worker_environment(name)
            print(
                "Hard routing cache entries",
                env.get(
                    "RTX_ROUTING_HARD_CACHE_ENTRIES",
                    env.get("RTX_ROUTING_RUNNER_CACHE_ENTRIES", 8),
                ),
                flush=True,
            )
            subprocess.run(cmd, check=True, env=env)
        rows = [
            checked(
                json.loads(output(seed).read_text()),
                name,
                opt,
                arm,
                seed,
                identity,
                steps=2 if smoke else STEPS,
            )
            for seed in seeds
        ]
        prior.extend(rows)
        match(prior)
        if not smoke and arm == "mx" and name not in ("dense32", "moe82"):
            threshold = root / name / opt / "margins.json"
            doc = margins(rows)
            if threshold.exists():
                if json.loads(threshold.read_text()) != doc:
                    raise ValueError("Control margins changed")
            else:
                if any(path(root, name, opt, "fixed", s).exists() for s in SEEDS):
                    raise ValueError(
                        "Candidate already exists without registered margins"
                    )
                with threshold.open("x") as f:
                    json.dump(doc, f, indent=2, allow_nan=False)
                    f.write("\n")
            print("MARGINS", name, opt, doc["loss"], doc["accuracy_pp"], flush=True)
    print("MATCHED", name, opt, len(prior), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument("names", nargs="+", choices=MODELS)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    for name in a.names:
        run(a.root, name, a.opt, a.smoke)
