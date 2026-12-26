"""Audit the four matched Dense32 cells and report training throughput."""

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

from .run_eden_matrix import checked, match


def report(root):
    rows = []
    for opt in ("muon", "adamw"):
        runs = []
        for mode in ("original", "direct", "third", "rht"):
            for seed in (711, 712, 713):
                r = json.loads(
                    (root / mode / "dense32" / opt / f"fixed-{seed}.json").read_text()
                )
                checked(r, "dense32", opt, "fixed", seed)
                runs.append(r)
                if r["axes"] != mode or any(
                    r[key] != runs[0][key]
                    for key in ("optim_recipe", "study_hash", "recipe_id")
                ):
                    raise ValueError("Changed experiment identity")
                t = r["records"]
                v = t[-1]
                rows.append(
                    {
                        "optimizer": opt,
                        "mode": mode,
                        "seed": seed,
                        "loss": v["native"]["loss"],
                        "accuracy": v["native"]["accuracy"],
                        "common_loss": v["common"]["loss"],
                        "common_accuracy": v["common"]["accuracy"],
                        "targets_per_second": stats.harmonic_mean(
                            x["tokens_per_second"] for x in t[2:]
                        ),
                        "peak_gib": max(x["peak_allocated"] for x in t[1:]) / 2**30,
                    }
                )
        match(runs)
        for i in range(3):
            for j in (3, 9):
                if (
                    runs[i]["records"][0]["native"]
                    != runs[i + j]["records"][0]["native"]
                ):
                    raise ValueError("Unexpected initial forward change")
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for i in range(0, len(rows), 3):
        cells = rows[i : i + 3]
        print(
            cells[0]["optimizer"],
            cells[0]["mode"],
            *[round(stats.mean(r[k] for r in cells), 6) for k in list(rows[0])[3:]],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
