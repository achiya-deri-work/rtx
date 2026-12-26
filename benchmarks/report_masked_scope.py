"""Check batch vs sample Sinkhorn against matched E32 masked-byte archives."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

from .report_e32_masked import ARMS, OPTS, SEEDS, measurements, report, write


def paired(sample, batch, screen, board, seed):
    for key in (
        "init",
        "task",
        "data",
        "validation",
        "params",
        "plans",
        "stack",
        "counts",
        "registered",
        "preparation",
        "device",
        "orders",
        "depth",
        "seed",
        "torch",
        "opt",
        "shape",
        "steps",
        "screen_hash",
    ):
        assert sample[key] == batch[key], key
    assert all(
        k not in sample and k not in batch for k in ("embedding", "shared_adjoint")
    )
    now, _ = measurements(sample, screen, board, seed, sample=True)
    old, _ = measurements(batch, screen, board, seed)
    for arm, label in zip(ARMS, ("ref", "nv"), strict=True):
        assert sample["history"][arm] != batch["history"][arm]
        for left, right in zip(batch["checks"], sample["checks"], strict=True):
            assert left["step"] == right["step"]
            a, b = (row["validation"][arm] for row in (left, right))
            yield {
                "optimizer": sample["opt"],
                "seed": seed,
                "precision": ("mx" if arm == "mx" else "nv"),
                "step": left["step"],
                "batch_loss": a[0],
                "sample_loss": b[0],
                "loss_change": b[0] - a[0],
                "batch_acc": a[1],
                "sample_acc": b[1],
                "acc_pp": (b[1] - a[1]) * 100,
                "common_loss_change": right["common_mx"][arm][0]
                - left["common_mx"][arm][0],
                "batch_ktps": old[label + "_ktps"],
                "sample_ktps": now[label + "_ktps"],
                "speed": now[label + "_ktps"] / old[label + "_ktps"],
            }


def compare(root, archive, corpus=None):
    screens = [
        archive / "maskstack0.json",
        archive.parent / "quant_prep/e32_decoder/stack/stack1.json",
    ]
    rows = []
    for i, opt in enumerate(OPTS):
        for seed in SEEDS:
            name = f"mlm{seed}{opt}{i}.json"
            current = json.loads((root / name).read_text())
            previous = json.loads((archive / name).read_text())
            rows.extend(paired(current, previous, screens[i].read_bytes(), i, seed))
    report(root, screens, corpus, sample=True)
    write(root / "scope.csv", rows)
    summary = []
    for opt in OPTS:
        for precision in ("mx", "nv"):
            final = [
                r
                for r in rows
                if r["optimizer"] == opt
                and r["precision"] == precision
                and r["step"] == 1500
            ]
            assert len(final) == len(SEEDS)
            entry = {"optimizer": opt, "precision": precision}
            for key in (
                "batch_loss",
                "sample_loss",
                "loss_change",
                "batch_acc",
                "sample_acc",
                "acc_pp",
                "common_loss_change",
                "speed",
                "sample_ktps",
            ):
                fn = median if key in ("speed", "sample_ktps") else mean
                entry[key] = fn(r[key] for r in final)
            entry["loss_sd"] = stdev(r["loss_change"] for r in final)
            entry["better_loss"] = sum(r["loss_change"] < 0 for r in final)
            summary.append(entry)
            print(opt, precision, entry)
    write(root / "scope_summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--archive", type=Path, default=Path("docs/nvfp4_goal/masked_e32"))
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    compare(args.root, args.archive, args.corpus)
