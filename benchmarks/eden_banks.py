"""Matched three-arm study for the E36 H128 square SiTU schedule."""

import argparse
import hashlib
import json
from pathlib import Path

from .eden_matrix import OPTIMIZERS, SEEDS, SOURCE_ROOT, make_ids, parameters, recipe_id
from .run_eden_matrix import match

POLICIES = ("mx", "dynamic", "constant")
SPEC = {
    "d": 768,
    "depth": 6,
    "heads": 12,
    "batch": 15,
    "intermediate": 1280,
    "experts": 36,
    "top_k": 6,
    "hidden": 128,
    "shared": 768,
    "seq": 512,
}
TILES = 36 * 768 * 128 * 6 // 256


def identity():
    h = hashlib.sha256(recipe_id().encode())
    for src in (
        Path(__file__),
        SOURCE_ROOT / "rtx/kernels/situ_overlap.py",
        SOURCE_ROOT / "rtx/kernels/situ_square_weights.py",
    ):
        h.update(src.read_bytes())
    return h.hexdigest()


def schedule():
    path = SOURCE_ROOT / "docs/nvfp4_goal/constant_banks/bankfull1.json"
    (row,) = json.loads(path.read_text())
    if row["shape"] != [36, 1280, 6, 768, 128] or row["plan"]["overlap_scan"] != "gate":
        raise ValueError("Unexpected source plan")
    return row["plan"]


def settings(root, opt, policy, steps):
    a = parameters(root, "moe82", opt, "mx" if policy == "mx" else "fixed", steps=steps)
    a.architecture = "moe89"
    a.batch = SPEC["batch"]
    a.model_spec = SPEC.copy()
    a.bank.update(
        count=36,
        top_k=6,
        plan=schedule(),
        mx_variant=2,
        fixed_weight_scale=policy == "constant",
    )
    a.output = root / opt / policy
    a.probe_expert_ranges = True
    return a


def file(root, opt, policy, seed):
    mode = "mx" if policy == "mx" else "fixed"
    return root / opt / policy / f"{mode}-{seed}.json"


def check(row, opt, policy, seed, steps, source):
    arm = "mx" if policy == "mx" else "fixed"
    expected = {
        "architecture": "moe89",
        "model_spec": SPEC,
        "bank_policy": policy,
        "bank_source": source,
        "optimizer": "AdamW" if opt == "adamw" else "Muon+AdamW",
        "params": 88999692,
        "active_params": 35915532,
        "projections": arm,
        "mlp": "mx_sparse_situ" if arm == "mx" else "eden_sparse_situ",
        "seed": seed,
        "seq": 512,
        "batch": 15,
        "width": 768,
        "stack": True,
        "steps": steps,
        "prenorm": "rms",
        "qk_norm": True,
        "sink": False,
        "optim_recipe": {
            "lr": 3e-4,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "clip": 1.0,
            "muon": None
            if opt == "adamw"
            else "logical_qkv_o_shared_routed_ns5_nesterov_0.95_match_rms_adamw",
        },
    }
    bank = {
        "count": 36,
        "top_k": 6,
        "capacity": 1280,
        "hidden": 128,
        "shared": 768,
        "pool": 7680,
        "nv_fixed_weight_scale": policy == "constant",
        "nv_rotation": 16,
        "nv_square_weights": True,
        "nv_route_gradient": "hidden",
        "nv_schedule": schedule(),
        "mx_variant": 2,
    }
    for data, fields in ((row, expected), (row["experts"], bank)):
        for k, v in fields.items():
            if data.get(k) != v:
                raise ValueError((k, data.get(k), v))
    if row["train_hash"] == row["validation_hash"]:
        raise ValueError("Split mismatch")
    records = row["records"]
    if [r["step"] for r in records] != list(range(0, steps + 1, 100)):
        raise ValueError("Missing updates")
    for r in records:
        for key in ("native", "common"):
            if not (0 < r[key]["loss"] < float("inf") and 0 <= r[key]["accuracy"] <= 1):
                raise ValueError("Invalid measurement")
        if r["step"] and not (
            0 < r["train_loss"] < float("inf")
            and 0 <= r["grad_norm_mean"] <= r["grad_norm_max"] < float("inf")
            and 0 <= r["clipped"] <= 100
            and r["peak_allocated"] > 0
        ):
            raise ValueError("Invalid update")
        if r["step"] > 100 and not 0 < r["tokens_per_second"] < float("inf"):
            raise ValueError("Invalid rate")
        for name in ("gate", "up", "down"):
            t = r["bank_ranges"][name]
            if not (
                t["tiles"] == TILES
                and 0 < t["max"] < float("inf")
                and 0 <= t["above6"] <= t["above4"] <= TILES
                and 0 <= t["below4"] <= t["below6"] <= TILES
            ):
                raise ValueError("Incomplete bank probe")
    return row


def paired(rows):
    # The only expert metadata field allowed to differ is the tested multiplier.
    match(
        [
            dict(
                r,
                experts={
                    k: v
                    for k, v in r["experts"].items()
                    if k != "nv_fixed_weight_scale"
                },
            )
            for r in rows
        ]
    )
    for key in ("recipe_id", "bank_source"):
        if len({r[key] for r in rows}) != 1:
            raise ValueError("Mixed " + key)


def run(root, opt, tokens, steps):
    import torch

    from .train_dense_situ import digest
    from .train_eden_projection import run as train

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    src = identity()
    ids = make_ids(settings(root, opt, "mx", steps), tokens, False)
    token_hash = digest([ids])
    verified = []
    for i, seed in enumerate(SEEDS):
        for policy in POLICIES[i:] + POLICIES[:i]:
            a = settings(root, opt, policy, steps)
            a.output.mkdir(parents=True, exist_ok=True)
            dest = file(root, opt, policy, seed)
            fresh = not dest.exists()
            if fresh:
                print("START", opt, policy, seed, flush=True)
                # Each fresh model owns distinct router objects guarded by Dynamo.
                # Retire the previous model's guards outside all timed intervals.
                torch.compiler.reset()
                train(a, seed, ids)
            row = json.loads(dest.read_text())
            if (
                src != identity()
                or a.recipe_id != row["recipe_id"]
                or row["tokens_hash"] != token_hash
            ):
                raise ValueError("Changed code or tokens")
            if fresh:
                row.update(bank_policy=policy, bank_source=src)
            check(row, opt, policy, seed, steps, src)
            verified.append(row)
            paired(verified)
            tmp = dest.with_suffix(".verified")
            tmp.write_text(json.dumps(row, indent=1, allow_nan=False) + "\n")
            tmp.replace(dest)
            print(
                "VERIFIED", opt, policy, seed, row["records"][-1]["native"], flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=OPTIMIZERS)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument(
        "--steps",
        type=int,
        choices=(100, 600, 3000),
        default=600,
        help="100 is a compilation smoke run without a steady throughput estimate",
    )
    a = p.parse_args()
    run(a.root, a.opt, a.tokens, a.steps)
