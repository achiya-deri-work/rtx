"""Matched weight-grid x rounding ablation, with common seeds for the shared branch."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import harmonic_mean, mean
from unittest.mock import patch

import torch

from . import (
    eden_sparse,
    profile_situ_axis_step,
    situ_axis_fit,
    situ_axis_pairs,
    situ_axis_rng,
)
from . import train_situ_axis_tiles as parent
from .compare_situ_one_pass import config
from .eden_matrix import MODELS, SEEDS, make_ids, parameters
from .report_situ_one_pass import save
from .run_eden_matrix import COUNTS, checked, match
from .train_situ_one_pass import NAME, SIZES, SPEC


def digest():
    h = hashlib.sha256(parent.digest().encode())
    for src in (__file__, situ_axis_fit.__file__, profile_situ_axis_step.__file__):
        h.update(Path(src).read_bytes())
    return h.hexdigest()


def expert(x, g, w, route, *, schedule, **kwargs):
    index, weight, inverse = route
    p = replace(schedule.plan(rotation_size=16, square_weights=True), gate_path="fma")
    return situ_axis_pairs.Fork.apply(x, g, w, weight, index, inverse, p, "ssrng")


def run(root, opt, bank, tokens=None):
    arms = [f"{b}_{r}" for b in ("base", bank) for r in ("sr", "rn")]
    plan = asdict(config(0)[1])
    if tokens is not None:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = False
        board = hashlib.sha256(
            str(torch.cuda.get_device_properties(0).uuid).encode()
        ).hexdigest()
    rows = []
    records = []
    for i, seed in enumerate(SEEDS):
        path = Path(NAME) / opt / f"mx-{seed}.json"
        ref = json.loads((parent.CONTROL / path).read_text())
        if (
            ref["study_hash"] != parent.parent.digest()
            or ref["routed_policy"] != "third"
        ):
            raise ValueError("Wrong history")
        if tokens is not None and board != ref["board"]:
            raise ValueError("Wrong GPU")
        records.append(ref)
        start = {}
        shift = (i + 2 * int(opt == "muon")) % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            dest = root / arm / path
            if tokens is not None and not dest.exists():
                args = parameters(root / arm, NAME, opt, "mx")
                args.bank["plan"] = plan
                args.mlp_precision = "fixed"
                args.probe_expert_ranges = True
                args.output.mkdir(parents=True, exist_ok=True)
                ids = make_ids(args, tokens, False)
                torch.compiler.reset()
                # Reserve one key even for nearest to keep all shared draws paired.
                with (
                    situ_axis_fit.policy(arm),
                    patch.object(eden_sparse, "situ_eden_routed_experts", expert),
                    patch.object(situ_axis_rng, "draw_key", profile_situ_axis_step.key),
                ):
                    parent.train.run(args, seed, ids)
                r = json.loads(dest.read_text())
                r.update(
                    routed_policy=arm,
                    board=board,
                    study_hash=digest(),
                    deterministic=True,
                    rng_hash=hashlib.sha256(
                        torch.cuda.get_rng_state().numpy().tobytes()
                    ).hexdigest(),
                )
                dest.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
            r = json.loads(dest.read_text())
            checked(r, NAME, opt, "mx", seed, mlp_arm="fixed")
            t = r["records"]
            if (
                r["study_hash"] != digest()
                or r["routed_policy"] != arm
                or r["board"] != ref["board"]
                or not r["deterministic"]
                or r["experts"]["nv_schedule"] != plan
                or start.setdefault(arm.split("_")[0], t[0]["native"]) != t[0]["native"]
                or start.setdefault("rng", r["rng_hash"]) != r["rng_hash"]
            ):
                raise ValueError("Changed study, seed stream or forward")
            records.append(r)
            match(records)
            rows.append(
                {
                    "opt": opt,
                    "seed": seed,
                    "policy": arm,
                    "loss": t[-1]["native"]["loss"],
                    "accuracy_pct": 100 * t[-1]["native"]["accuracy"],
                    "common_loss": t[-1]["common"]["loss"],
                    "k_tokens_s": harmonic_mean(v["tokens_per_second"] for v in t[2:])
                    / 1000,
                    "peak_mib": max(v["peak_allocated"] for v in t[1:]) / 2**20,
                }
            )
            print("checked", rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=("adamw", "muon", "report"))
    p.add_argument("bank", choices=("fit", "tail", "three"))
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    with patch.dict(MODELS, {NAME: SPEC}), patch.dict(COUNTS, {NAME: SIZES}):
        if a.opt != "report":
            run(a.root, a.opt, a.bank, a.tokens)
        else:
            rows = []
            for opt in ("adamw", "muon"):
                rows.extend(run(a.root, opt, a.bank))
            save(a.root / "training.csv", rows)
            for opt in ("adamw", "muon"):
                for arm in sorted({r["policy"] for r in rows}):
                    group = [r for r in rows if r["opt"] == opt and r["policy"] == arm]
                    print(
                        opt,
                        arm,
                        *[
                            round(mean(v[k] for v in group), 5)
                            for k in list(group[0])[3:]
                        ],
                    )
