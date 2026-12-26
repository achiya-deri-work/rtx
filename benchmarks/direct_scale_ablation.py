"""Complete the D512 3K factorial against the existing control trajectories."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from . import direct_scale_duration as study
from .report_direct_scale_duration import verify
from .report_eden_duration import paired
from .report_eden_matrix import write


def run(root, shard, tokens, report):
    mx, _ = study.controls(root)
    identity = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    all_records = list(mx)
    for m in ("base", "both"):
        all_records.extend(study.load(root, m, s) for s in study.SEEDS)
    verify(all_records)
    rows = []
    for i, control in enumerate(mx):
        if not report and i % 2 != shard:
            continue
        seed = control["seed"]
        by_mode = {"mx": control}
        for mode in ("fit", "near") if i % 2 == 0 else ("near", "fit"):
            dest = study.path(root, mode, seed)
            if not report and not dest.exists():
                args = study.parameters(
                    root / mode, study.NAME, "muon", "fixed", steps=study.STEPS
                )
                args.mlp_precision = "fixed"
                args.output.mkdir(parents=True, exist_ok=True)
                ids = study.make_ids(args, tokens, False)
                torch.compiler.reset()
                print("START", seed, mode, flush=True)
                with patch.object(
                    study.train,
                    "eden_projection",
                    partial(study.probe.projection, mode=mode, reserve=False),
                ):
                    study.train.run(args, seed, ids)
                rec = json.loads(dest.read_text())
                rec.update(
                    strategy=mode,
                    digest=study.source(),
                    shard=shard,
                    board_hash=hashlib.sha256(
                        str(torch.cuda.get_device_properties(0).uuid).encode()
                    ).hexdigest(),
                    ablation=identity,
                )
                dest.write_text(json.dumps(rec, allow_nan=False, indent=2) + "\n")
            r = study.load(root, mode, seed)
            if r["ablation"] != identity:
                raise ValueError("Ablation runner changed")
            by_mode[mode] = r
            all_records.append(r)
            verify(all_records)
            print("DONE", seed, mode, r["records"][-1]["native"], flush=True)
        for m in ("base", "both"):
            by_mode[m] = study.load(root, m, seed)
        for a, b in (("base", "near"), ("fit", "both")):
            if by_mode[a]["records"][0]["native"] != by_mode[b]["records"][0]["native"]:
                raise ValueError(
                    "Initial native evaluations differ within forward policy"
                )
        for m in ("base", "fit", "near", "both"):
            _, stat = paired(control, by_mode[m])
            rows.append({"policy": m, "seed": seed, **stat})
    if report:
        write(root, "factorial", rows)
        for m in ("base", "fit", "near", "both"):
            print(
                m,
                {
                    k: round(mean(r[k] for r in rows if r["policy"] == m), 6)
                    for k in (
                        "nv_loss",
                        "nv_accuracy_pp",
                        "nv_common_loss",
                        "late_delta_loss",
                        "nv_ktps",
                    )
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--report", action="store_true")
    opts.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = parser.parse_args()
    with (
        patch.dict(study.MODELS, {study.NAME: study.SPEC}),
        patch.dict(study.COUNTS, {study.NAME: (study.PARAMS, study.PARAMS)}),
    ):
        run(a.root, a.shard, a.tokens, a.report)
