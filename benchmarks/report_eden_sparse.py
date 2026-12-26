"""Audit the full paired 2 x 2 sparse training experiment."""

import argparse
import csv
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from .report_eden_training import compare, read

SEEDS = (711, 712, 713)
CELLS = {
    "control": ("mx", "mx"),
    "projection": ("fixed", "mx"),
    "experts": ("mx", "fixed"),
    "both": ("fixed", "fixed"),
}


def cell(root, optimizer, seed, projection, mlp):
    base = root if projection == mlp else root / ("mlp_" + mlp)
    base = base / "sparse"
    if optimizer == "Muon+AdamW":
        base = base / "muon"
    path = base / f"{projection}-{seed}.json"
    study = read(path)
    expected = {
        "seed": seed,
        "optimizer": optimizer,
        "steps": 600,
        "stack": True,
        "projections": projection,
        "mlp": ("mx" if mlp == "mx" else "eden") + "_sparse_situ",
        "qk_norm": True,
        "sink": False,
        "prenorm": "rms",
        "batch": 16,
        "seq": 512,
        "width": 768,
    }
    if any(study[k] != v for k, v in expected.items()) or "out_proj_schedule" in study:
        raise ValueError(f"Unexpected recipe in {path}")
    experts = study["experts"]
    if [
        experts[k] for k in ("count", "hidden", "shared", "top_k", "capacity", "pool")
    ] != [32, 128, 768, 4, 1024, 8192]:
        raise ValueError(f"Unexpected expert shape in {path}")
    records = study["records"]
    if [r["step"] for r in records] != list(range(0, 601, 100)):
        raise ValueError(f"Incomplete trajectory in {path}")
    for r in records:
        for mode in ("native", "common"):
            if not (isfinite(r[mode]["loss"]) and 0 <= r[mode]["accuracy"] <= 1):
                raise ValueError(f"Invalid readout in {path}")
        if r["step"] and not all(
            isfinite(r[k]) for k in ("train_loss", "grad_norm_max", "grad_norm_mean")
        ):
            raise ValueError(f"Nonfinite training in {path}")
    for proj in ("qkv_range", "out_range"):
        if records[-1][proj]["elements"] != 16 * 8192 * 768 * 6:
            raise ValueError(f"Incomplete projection probe in {path}")
    return study


def summarize(root):
    pairs, summary, interactions = [], [], []
    hashes = {}
    data = set()
    for optimizer in ("AdamW", "Muon+AdamW"):
        trials = []
        for seed in SEEDS:
            arms = {
                label: cell(root, optimizer, seed, *spec)
                for label, spec in CELLS.items()
            }
            ref = arms["control"]
            hashes.setdefault(seed, ref["init_hash"])
            data.add((ref["train_hash"], ref["validation_hash"]))
            if hashes[seed] != ref["init_hash"] or len(data) != 1:
                raise ValueError("Unmatched optimizer inputs")
            for name, study in arms.items():
                for k in ("experts", "optim_recipe", "torch", "device"):
                    if study[k] != ref[k]:
                        raise ValueError(f"Mismatched {k} in {name}")
                pair = compare(ref, study)
                rows = study["records"][1:]
                final = rows[-1]
                row = {
                    "optimizer": optimizer,
                    "cell": name,
                    "seed": seed,
                    "loss": pair["nv_loss"],
                    "accuracy_pct": 100 * final["native"]["accuracy"],
                    "common_loss": final["common"]["loss"],
                    "loss_gap": pair["loss_gap"],
                    "accuracy_gap_pp": pair["accuracy_gap_pp"],
                    "common_gap": pair["common_gap"],
                    "tps": pair["nv_tps"],
                    "speed": pair["nv_tps"] / pair["mx_tps"],
                    "peak_gib": pair["nv_peak_gib"],
                    "clip_pct": 100 * sum(r["clipped"] for r in rows) / 600,
                    "max_grad": max(r["grad_norm_max"] for r in rows),
                    "input_max": max(
                        final[k]["amax"] for k in ("qkv_range", "out_range")
                    ),
                    "over14": sum(
                        final[k]["over14"] for k in ("qkv_range", "out_range")
                    ),
                }
                trials.append(row)
            signed = [1, -1, -1, 1]
            values = [
                arms[k]["records"][-1]
                for k in ("both", "projection", "experts", "control")
            ]
            interactions.append(
                {
                    "optimizer": optimizer,
                    "seed": seed,
                    **{
                        f"{mode}_interaction": sum(
                            s * v[mode]["loss"]
                            for s, v in zip(signed, values, strict=True)
                        )
                        for mode in ("native", "common")
                    },
                }
            )
        for name in CELLS:
            group = [r for r in trials if r["cell"] == name]
            stats = {
                k: mean(x[k] for x in group)
                for k in group[0]
                if k not in ("optimizer", "cell", "seed")
            }
            for k in (
                "loss",
                "accuracy_pct",
                "loss_gap",
                "accuracy_gap_pp",
                "common_gap",
            ):
                stats[k + "_sd"] = stdev(r[k] for r in group)
            # Exploratory one-sided Student bounds for three paired seeds.
            stats["loss_gap_upper"] = stats["loss_gap"] + 2.91998558 * stats[
                "loss_gap_sd"
            ] / sqrt(3)
            stats["accuracy_gap_lower_pp"] = stats[
                "accuracy_gap_pp"
            ] - 2.91998558 * stats["accuracy_gap_pp_sd"] / sqrt(3)
            summary.append({"optimizer": optimizer, "cell": name, **stats})
        pairs.extend(trials)
    if len(set(hashes.values())) != len(SEEDS):
        raise ValueError("Seeds reused the same initialization")
    return {"matched": pairs, "summary": summary, "interactions": interactions}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    for stem, rows in summarize(root).items():
        with (root / "sparse" / (stem + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
