"""Audit V-only interventions against their own three-seed controls."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .eden_matrix import SEEDS
from .eden_value_probe import ARMS, STUDIES, validate
from .report_eden_matrix import write
from .report_eden_qkv import METRICS, effects
from .run_eden_matrix import match


def report(root, study):
    runs, trajectory, contributions = [], [], []
    for seed in SEEDS:
        arms = {}
        for arm in ARMS:
            r = json.loads((root / study / arm / f"fixed-{seed}.json").read_text())
            validate(r, study, arm, seed)
            arms[arm] = r
            runs.append(r)
        match(runs)
        for records in zip(*(r["records"] for r in arms.values()), strict=True):
            points = {}
            for arm, row in zip(ARMS, records, strict=True):
                points[arm] = {
                    "loss": row["native"]["loss"],
                    "accuracy_pp": 100 * row["native"]["accuracy"],
                    "common_loss": row["common"]["loss"],
                    "common_accuracy_pp": 100 * row["common"]["accuracy"],
                }
                trajectory.append(
                    {"seed": seed, "step": row["step"], "arm": arm, **points[arm]}
                )
            for metric in METRICS:
                v = {arm: p[metric] for arm, p in points.items()}
                contributions.append(
                    {
                        "seed": seed,
                        "step": records[0]["step"],
                        "metric": metric,
                        **effects(v, "xw", "control"),
                    }
                )
    end = runs[0]["steps"]
    write(root, study + "_trajectory", trajectory)
    write(root, study + "_effects", contributions)
    for arm in ARMS:
        values = [p for p in trajectory if p["arm"] == arm and p["step"] == end]
        print(study, arm, *[round(mean(p[k] for p in values), 7) for k in METRICS])
    for metric in METRICS:
        vals = [p for p in contributions if p["metric"] == metric and p["step"] == end]
        print(
            metric,
            {
                k: round(mean(p[k] for p in vals), 7)
                for k in ("total", "x", "w", "interaction_xw")
            },
        )
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    match([r for study in STUDIES for r in report(a.root, study)])
