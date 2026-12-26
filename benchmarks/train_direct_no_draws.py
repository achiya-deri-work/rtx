"""Repeat the joint intervention without reserving unused projection draws."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from . import train_direct_scale_probe as trial


def run(root, opt, tokens, report):
    trial.run(root, opt, tokens, True)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    values = []
    for seed in trial.SEEDS:
        args = trial.parameters(root / "no_draws", trial.NAME, opt, "fixed")
        args.mlp_precision = "fixed"
        dest = args.output / f"fixed-{seed}.json"
        if not report:
            if dest.exists():
                raise FileExistsError(dest)
            torch.compiler.reset()
            args.output.mkdir(parents=True, exist_ok=True)
            ids = trial.make_ids(args, tokens, False)
            with patch.object(
                trial.train,
                "eden_projection",
                partial(trial.probe.projection, mode="both", reserve=False),
            ):
                trial.train.run(args, seed, ids)
        r = json.loads(dest.read_text())
        trial.checked(r, trial.NAME, opt, "fixed", seed, mlp_arm="fixed")
        control = json.loads(
            (root / "both" / dest.relative_to(root / "no_draws")).read_text()
        )
        trial.match([control, r])
        if not report:
            r.update(
                strategy="no_draws",
                study_hash=control["study_hash"],
                driver_hash=digest,
            )
            dest.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
        if (
            r["strategy"] != "no_draws"
            or r["driver_hash"] != digest
            or any(r[k] != control[k] for k in ("study_hash", "optim_recipe"))
            or r["records"][0]["native"] != control["records"][0]["native"]
        ):
            raise ValueError("No-draw run differs from factorial recipe")
        values.append(r["records"][-1])
    print(
        "summary",
        opt,
        "no_draws",
        *[
            round(mean(r[readout][key] for r in values), 6)
            for readout in ("native", "common")
            for key in ("loss", "accuracy")
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=["muon", "adamw"])
    p.add_argument("--report", action="store_true")
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    with (
        patch.dict(trial.MODELS, {trial.NAME: trial.SPEC}),
        patch.dict(trial.COUNTS, {trial.NAME: (trial.PARAMS, trial.PARAMS)}),
    ):
        run(a.root, a.opt, a.tokens, a.report)
