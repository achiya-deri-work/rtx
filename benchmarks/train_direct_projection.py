"""D512 fixed SiTU with MXFP8, reconstructed or direct NVFP4 projections."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_direct_projection as direct

from . import train_eden_projection as train
from .eden_matrix import MODELS, Model, make_ids, parameters
from .run_eden_matrix import COUNTS, checked, match

NAME = "dense18"
SPEC = Model(512, 6, 8, 8, 1280)
PARAMS = 18_233_088
MODES = ("mx", "fixed", "direct")
SEEDS = (711, 712, 713)


def direct_layer(x, w, **kwargs):
    if kwargs["packing"] != "fixed":
        raise ValueError("Expected fixed scales")
    if w.shape[0] == 1536:
        return direct.direct_projection(x, w, fwd="projection_wide", dw="64x128")
    if w.shape[0] != 512:
        raise ValueError("Unexpected output width")
    return direct.direct_projection(x, w, dw="64x64")


def control(x, w, **kwargs):
    return direct_eden(
        x,
        w,
        packing="fixed",
        joint_dy=True,
        join=True,
        fused_peaks=w.shape[0] == 1536,
        k128=True,
        dw_tile="64x128" if w.shape[0] == 1536 else "64x64",
    )


direct_eden = train.eden_projection


def run(root, opt, tokens, report):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    records = []
    digest = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(direct.__file__).read_bytes()
        + (Path(direct.__file__).parent / "kernels" / "eden_direct.py").read_bytes()
    ).hexdigest()
    for i, seed in enumerate(SEEDS):
        for mode in MODES[i:] + MODES[:i]:
            arm = "mx" if mode == "mx" else "fixed"
            args = parameters(root / mode, NAME, opt, arm)
            args.mlp_precision = "fixed"
            dest = args.output / f"{arm}-{seed}.json"
            if not report:
                if dest.exists():
                    raise FileExistsError(dest)
                torch.compiler.reset()
                args.output.mkdir(parents=True, exist_ok=True)
                ids = make_ids(args, tokens, False)
                with patch.object(
                    train,
                    "eden_projection",
                    direct_layer if mode == "direct" else control,
                ):
                    train.run(args, seed, ids)
            r = json.loads(dest.read_text())
            checked(r, NAME, opt, arm, seed, mlp_arm="fixed")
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
                raise ValueError("Mismatched strategy, code or settings")
            print("DONE", seed, mode, r["records"][-1]["native"], flush=True)
    for seed in SEEDS:
        initial = [
            r["records"][0]["native"]
            for r in records
            if r["seed"] == seed and r["strategy"] != "mx"
        ]
        if initial[0] != initial[1]:
            raise ValueError("Forward mismatch")
    for mode in MODES:
        t = [r["records"] for r in records if r["strategy"] == mode]
        print(
            "summary",
            opt,
            mode,
            *[
                round(statistics.mean(x), 6)
                for x in zip(
                    *[
                        (
                            v[-1]["native"]["loss"],
                            v[-1]["native"]["accuracy"],
                            v[-1]["common"]["loss"],
                            statistics.harmonic_mean(
                                a["tokens_per_second"] for a in v[2:]
                            )
                            / 1000,
                            max(a["peak_allocated"] for a in v[1:]) / 2**30,
                        )
                        for v in t
                    ],
                    strict=True,
                )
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
