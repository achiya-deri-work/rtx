"""Audit the matched MoE82 gate preparation cells and report training throughput."""

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

from .run_eden_matrix import checked, match


def report(root, grids=False):
    modes = ("original", "joined6", "clip") if grids else ("original", "joined6")
    grid_hashes = set()
    rows = []
    for opt in ("muon", "adamw"):
        runs = []
        for mode in modes:
            folder = "clip/joined6" if mode == "clip" else mode
            for seed in (711, 712, 713):
                r = json.loads(
                    (root / folder / "moe82" / opt / f"fixed-{seed}.json").read_text()
                )
                checked(r, "moe82", opt, "fixed", seed)
                runs.append(r)
                if mode == "clip":
                    grid_hashes.add(r["grid_hash"])
                    if r["weight_fit"] != [6.0, 6.75] or len(grid_hashes) != 1:
                        raise ValueError("Inconsistent weight fits")
                if r["gate_pack"] != folder.split("/")[-1] or any(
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
            if runs[i]["records"][0]["native"] != runs[i + 3]["records"][0]["native"]:
                raise ValueError("Unexpected initial forward change")
            if (
                grids
                and runs[i]["records"][0]["native"]
                == runs[i + 6]["records"][0]["native"]
            ):
                raise ValueError("Missing weight intervention")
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
    p.add_argument("--grids", action="store_true")
    args = p.parse_args()
    report(args.root, args.grids)
