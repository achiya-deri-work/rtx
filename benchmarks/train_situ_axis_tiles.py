"""Full E32 training check for on-demand rounding with serial products."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import harmonic_mean, mean
from unittest.mock import patch

import torch

from . import eden_sparse, situ_axis_pairs, situ_axis_rng, situ_axis_tiles
from . import train_eden_projection as train
from . import train_situ_down_save as parent
from .compare_situ_axis_tiles import schedule
from .compare_situ_one_pass import config
from .eden_matrix import MODELS, SEEDS, STEPS, make_ids, parameters
from .report_situ_one_pass import save
from .run_eden_matrix import COUNTS, checked, match
from .train_situ_one_pass import NAME, SIZES, SPEC

CONTROL = Path("docs/nvfp4_goal/down_save/train/third")
TAG = "x64+pairss+rng"


def digest():
    return hashlib.sha256(
        Path(__file__).read_bytes()
        + parent.digest().encode()
        + b"".join(
            Path(m.__file__).read_bytes()
            for m in (situ_axis_pairs, situ_axis_rng, situ_axis_tiles)
        )
    ).hexdigest()


def run_one(root, opt, seed, plan, board, tokens):
    args = parameters(root, NAME, opt, "mx")
    args.bank["plan"] = plan
    args.mlp_precision = "fixed"
    args.probe_expert_ranges = True
    args.output.mkdir(parents=True, exist_ok=True)
    ids = make_ids(args, tokens, False)
    path = args.output / f"mx-{seed}.json"

    def expert(x, g, w, route, *, schedule, **kwargs):
        index, weight, inverse = route
        p = schedule.plan(rotation_size=16, square_weights=True)
        return situ_axis_pairs.Fork.apply(x, g, w, weight, index, inverse, p, "ssrng")

    torch.compiler.reset()
    with schedule(TAG), patch.object(eden_sparse, "situ_eden_routed_experts", expert):
        train.run(args, seed, ids)
    r = json.loads(path.read_text())
    r.update(routed_policy=TAG, study_hash=digest(), board=board)
    path.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")


def run(root, opt, tokens=None):
    plan = asdict(config(0)[1])
    if tokens is not None:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        board = hashlib.sha256(
            str(torch.cuda.get_device_properties(0).uuid).encode()
        ).hexdigest()
    records = []
    rows = []
    for seed in SEEDS:
        path = Path(NAME) / opt / f"mx-{seed}.json"
        ref = json.loads((CONTROL / path).read_text())
        if (
            ref["study_hash"] != parent.digest()
            or ref["routed_policy"] != "third"
            or (tokens is not None and board != ref["board"])
        ):
            raise ValueError("Wrong control or GPU")
        dest = root / path
        if tokens is not None and not dest.exists():
            run_one(root, opt, seed, plan, board, tokens)
        r = json.loads(dest.read_text())
        if (
            r["study_hash"] != digest()
            or r["routed_policy"] != TAG
            or r["board"] != ref["board"]
            or r["optim_recipe"] != ref["optim_recipe"]
            or r["experts"]["nv_schedule"] != plan
            or r["records"][0]["native"] != ref["records"][0]["native"]
        ):
            raise ValueError("Mismatch in study or initial native output")
        for trial in (ref, r):
            checked(trial, NAME, opt, "mx", seed, steps=STEPS, mlp_arm="fixed")
            records.append(trial)
            t = trial["records"]
            rows.append(
                {
                    "opt": opt,
                    "seed": seed,
                    "policy": trial["routed_policy"],
                    "loss": t[-1]["native"]["loss"],
                    "accuracy_pct": 100 * t[-1]["native"]["accuracy"],
                    "common_loss": t[-1]["common"]["loss"],
                    "k_tokens_s": harmonic_mean(v["tokens_per_second"] for v in t[2:])
                    / 1000,
                    "peak_mib": max(v["peak_allocated"] for v in t[1:]) / 2**20,
                }
            )
        match(records)
        print("CHECKED", opt, seed, rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=("adamw", "muon", "report"))
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    with patch.dict(MODELS, {NAME: SPEC}), patch.dict(COUNTS, {NAME: SIZES}):
        if a.opt == "report":
            rows = []
            for opt in ("adamw", "muon"):
                rows.extend(run(a.root, opt))
                for tag in ("third", TAG):
                    group = [v for v in rows if v["opt"] == opt and v["policy"] == tag]
                    print(
                        opt,
                        tag,
                        *[
                            round(mean(v[k] for v in group), 5)
                            for k in list(group[0])[3:]
                        ],
                    )
            save(a.root / "training.csv", rows)
        else:
            run(a.root, a.opt, a.tokens)
