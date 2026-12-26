"""Cross the forward refit with gradient-scale rounding in the D512 decoder."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from . import direct_scale_probe as probe
from . import train_eden_projection as train
from .eden_matrix import MODELS, make_ids, parameters
from .run_eden_matrix import COUNTS, checked, match
from .train_direct_projection import NAME, PARAMS, SEEDS, SPEC, direct

MODES = ("base", "fit", "near", "both")


def run(root, opt, tokens, report):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    records = []
    digest = hashlib.sha256(
        b"".join(
            Path(f).read_bytes()
            for f in (__file__, probe.__file__, direct.__file__, train.__file__)
        )
    ).hexdigest()
    for i, seed in enumerate(SEEDS):
        for mode in MODES[i:] + MODES[:i]:
            args = parameters(root / mode, NAME, opt, "fixed")
            args.mlp_precision = "fixed"
            dest = args.output / f"fixed-{seed}.json"
            if not report:
                if dest.exists():
                    raise FileExistsError(dest)
                torch.compiler.reset()
                args.output.mkdir(parents=True, exist_ok=True)
                ids = make_ids(args, tokens, False)
                with patch.object(
                    train, "eden_projection", partial(probe.projection, mode=mode)
                ):
                    train.run(args, seed, ids)
            r = json.loads(dest.read_text())
            checked(r, NAME, opt, "fixed", seed, mlp_arm="fixed")
            if not report:
                r.update(strategy=mode, study_hash=digest)
                dest.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
            records.append(r)
            match(records)
            if (
                r.get("strategy") != mode
                or r.get("study_hash") != digest
                or r["optim_recipe"] != records[0]["optim_recipe"]
            ):
                raise ValueError("Mismatched recipe or code")
            print("DONE", seed, mode, r["records"][-1]["native"], flush=True)
        by_mode = {
            r["strategy"]: r["records"][0]["native"]
            for r in records
            if r["seed"] == seed
        }
        if (
            by_mode["base"] != by_mode["near"]
            or by_mode["fit"] != by_mode["both"]
            or by_mode["fit"] == by_mode["base"]
        ):
            raise ValueError("Initial forward mismatch")
    for mode in MODES:
        rows = [r["records"][-1] for r in records if r["strategy"] == mode]
        print(
            "summary",
            opt,
            mode,
            *[
                round(mean(r[readout][key] for r in rows), 6)
                for readout in ("native", "common")
                for key in ("loss", "accuracy")
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("opt", choices=["muon", "adamw"])
    p.add_argument("--report", action="store_true")
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    with patch.dict(MODELS, {NAME: SPEC}), patch.dict(COUNTS, {NAME: (PARAMS, PARAMS)}):
        run(a.root, a.opt, a.tokens, a.report)
