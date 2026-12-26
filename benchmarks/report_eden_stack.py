"""Check the combined 600-step experiment against its predeclared margins."""

import argparse
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from .report_eden_training import compare, read


def summarize(folder):
    rows = []
    for optimizer in ("adamw", "muon"):
        base = folder if optimizer == "adamw" else folder / "muon"
        margin, acc = (
            (0.009889, 0.38476) if optimizer == "adamw" else (0.005231, 0.12148)
        )
        for label in ("rms", "tanhnorm", "dyt"):
            path = base if label == "rms" else base / label
            pairs = []
            maximum = []
            for seed in (711, 712, 713):
                mx, nv = [
                    read(path / f"{mode}-{seed}.json") for mode in ("mx", "fixed")
                ]
                if not (
                    mx["stack"]
                    and nv["stack"]
                    and mx["mlp"] == "mx_situ"
                    and nv["mlp"] == "eden_situ"
                ):
                    raise ValueError("Expected combined precision arms")
                if (mx["optimizer"], mx["prenorm"], mx["steps"], mx["seed"]) != (
                    "AdamW" if optimizer == "adamw" else "Muon+AdamW",
                    label,
                    600,
                    seed,
                ):
                    raise ValueError("Wrong training recipe")
                metrics = compare(mx, nv)
                for arm, study in (("mx", mx), ("nv", nv)):
                    metrics[arm + "_accuracy_pct"] = (
                        study["records"][-1]["native"]["accuracy"] * 100
                    )
                    metrics[arm + "_clip_fraction"] = (
                        sum(r["clipped"] for r in study["records"][1:]) / study["steps"]
                    )
                    metrics[arm + "_max_grad"] = max(
                        r["grad_norm_max"] for r in study["records"][1:]
                    )
                pairs.append(metrics)
                last = nv["records"][-1]
                maximum.append(last)
                for k in ("qkv_range", "out_range"):
                    assert last[k]["elements"] == 16 * 8192 * 768 * 6

            # One-sided 95th Student quantile with df=2. All comparisons
            # are pilot diagnostics and have no family-wise correction.
            def bound(k, sign, pairs=pairs):
                values = [p[k] for p in pairs]
                return mean(values) + sign * 2.91998558 * stdev(values) / sqrt(3)

            loss_hi = bound("loss_gap", 1)
            acc_lo = bound("accuracy_gap_pp", -1)
            rows.append(
                {
                    "optimizer": optimizer,
                    "prenorm": label,
                    **{k: mean(p[k] for p in pairs) for k in pairs[0] if k != "seed"},
                    "loss_upper": loss_hi,
                    "acc_lower_pp": acc_lo,
                    "within": loss_hi <= margin and acc_lo >= -acc,
                    "weight_max": max(r["peak_weight"] for r in maximum),
                    **{
                        k + "_max": max(r[k + "_range"]["amax"] for r in maximum)
                        for k in ("qkv", "out")
                    },
                    **{
                        axis: sum(
                            r[k][axis]
                            for r in maximum
                            for k in ("qkv_range", "out_range")
                        )
                        for axis in ("over14", "over21", "elements")
                    },
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    rows = summarize(folder)
    with (folder / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
