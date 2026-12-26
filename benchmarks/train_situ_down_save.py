"""Compare the direct expert adjoints to the matching one-pass training controls."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from . import eden_sparse, situ_down_save, situ_forward_save, situ_one_pass
from . import train_eden_projection as train
from .compare_situ_one_pass import config
from .eden_matrix import MODELS, SEEDS, STEPS, make_ids, parameters
from .run_eden_matrix import COUNTS, checked, match
from .train_situ_one_pass import NAME, SIZES, SPEC

CONTROL = Path("docs/nvfp4_goal/one_pass/train/fused")
ARMS = ("both", "third")


def digest():
    return hashlib.sha256(
        Path(__file__).read_bytes()
        + b"".join(
            Path(m.__file__).read_bytes()
            for m in (situ_down_save, situ_one_pass, situ_forward_save)
        )
    ).hexdigest()


def train_one(a, seed, arm, plan, board):
    args = parameters(a.root / arm, NAME, a.opt, "mx")
    args.bank["plan"] = plan
    args.mlp_precision = "fixed"
    args.probe_expert_ranges = True
    args.output.mkdir(parents=True, exist_ok=True)
    ids = make_ids(args, a.tokens, False)
    path = args.output / f"mx-{seed}.json"

    def expert(x, g, w, route, *, schedule, **kwargs):
        index, weight, inverse = route
        p = schedule.plan(rotation_size=16, square_weights=True)
        return situ_down_save.DownSave.apply(x, g, w, weight, index, inverse, p, arm)

    torch.compiler.reset()
    with patch.object(eden_sparse, "situ_eden_routed_experts", expert):
        train.run(args, seed, ids)
    r = json.loads(path.read_text())
    r.update(routed_policy=arm, study_hash=digest(), board=board)
    path.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")


def run(a):
    plan = asdict(config(0)[1])
    if not a.report:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        board = hashlib.sha256(
            str(torch.cuda.get_device_properties(0).uuid).encode()
        ).hexdigest()
    records = []
    for seed in a.seeds:
        path = Path(NAME) / a.opt / f"mx-{seed}.json"
        ref = json.loads((CONTROL / path).read_text())
        checked(ref, NAME, a.opt, "mx", seed, steps=STEPS, mlp_arm="fixed")
        if ref["routed_policy"] != "fused" or (not a.report and board != ref["board"]):
            raise ValueError("Wrong policy or board for paired training")
        records.append(ref)
        for arm in ARMS if seed % 2 else ARMS[::-1]:
            dest = a.root / arm / path
            if not a.report and not dest.exists():
                train_one(a, seed, arm, plan, board)
            r = json.loads(dest.read_text())
            checked(r, NAME, a.opt, "mx", seed, steps=STEPS, mlp_arm="fixed")
            if (
                r["study_hash"] != digest()
                or r["routed_policy"] != arm
                or r["board"] != ref["board"]
                or r["optim_recipe"] != ref["optim_recipe"]
                or r["experts"]["nv_schedule"] != plan
            ):
                raise ValueError("Mismatch in study identity or recipe")
            records.append(r)
            match(records)
            if (
                arm == "both"
                and r["records"][0]["native"] != ref["records"][0]["native"]
            ):
                raise ValueError(
                    "The unchanged forward must have identical initial metrics"
                )
            print("CHECKED", seed, arm, r["records"][-1]["native"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    with patch.dict(MODELS, {NAME: SPEC}), patch.dict(COUNTS, {NAME: SIZES}):
        run(a)
