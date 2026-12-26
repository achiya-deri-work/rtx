"""Compare paired sparse Muon curves under three global clipping policies."""

import argparse
import csv
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from .report_eden_sparse import SEEDS, cell
from .report_eden_training import compare


def upper_bound(values):
    return mean(values) + 2.91998558 * stdev(values) / sqrt(3)


def study(original, output):
    paired, summary = [], []
    reference = {}
    for label, limit in (("1", 1.0), ("4", 4.0), ("none", None)):
        trials = []
        root = original if label == "1" else output / ("clip_" + label)
        for seed in SEEDS:
            arms = {k: cell(root, "Muon+AdamW", seed, k, k) for k in ("mx", "fixed")}
            row = {"clip": label, **compare(arms["mx"], arms["fixed"])}
            for k, trial in arms.items():
                recipe = trial["optim_recipe"]
                if label == "1":
                    reference[seed, k] = trial
                ref = reference[seed, k]
                compare(ref, trial)
                if (
                    recipe != {**ref["optim_recipe"], "clip": limit}
                    or trial["experts"] != ref["experts"]
                    or trial["torch"] != ref["torch"]
                    or trial["records"][0] != ref["records"][0]
                ):
                    raise ValueError(
                        f"Changed initial readout, recipe or schedule for {k} {seed}"
                    )
                steps = trial["records"][1:]
                if any(
                    not 0 <= r["clipped"] <= 100
                    or (limit is None and r["clipped"])
                    or not isfinite(r["grad_norm_max"])
                    for r in steps
                ):
                    raise ValueError("Invalid clipping log")
                prefix = "nv" if k == "fixed" else "mx"
                row[prefix + "_accuracy_pct"] = steps[-1]["native"]["accuracy"] * 100
                row[prefix + "_clip_pct"] = sum(r["clipped"] for r in steps) / 6
                row[prefix + "_above_one_pct"] = (
                    sum(r["above_one"] if label != "1" else r["clipped"] for r in steps)
                    / 6
                )
                row[prefix + "_loss_change"] = (
                    steps[-1]["native"]["loss"] - ref["records"][-1]["native"]["loss"]
                )
                row[prefix + "_grad_max"] = max(r["grad_norm_max"] for r in steps)
            row["gap_change"] = row["nv_loss_change"] - row["mx_loss_change"]
            trials.append(row)
        paired.extend(trials)
        stats = {
            "clip": label,
            **{
                k: mean(x[k] for x in trials)
                for k in trials[0]
                if k not in ("clip", "seed")
            },
        }
        for k in ("loss_gap", "gap_change"):
            stats[k + "_upper"] = upper_bound([x[k] for x in trials])
        stats["accuracy_gap_lower_pp"] = -upper_bound(
            [-x["accuracy_gap_pp"] for x in trials]
        )
        stats["promising"] = (
            stats["gap_change_upper"] < 0 and stats["nv_loss_change"] < 0
        )
        stats["inside_margins"] = (
            stats["loss_gap_upper"] <= 0.0026981
            and stats["accuracy_gap_lower_pp"] >= -0.02573
        )
        summary.append(stats)
    return {"matched": paired, "summary": summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    for stem, rows in study(args.original, args.output).items():
        with (args.output / (stem + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
