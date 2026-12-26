"""Paired QKV ablations with all intervention orders weighted equally."""

import argparse
import json
from itertools import combinations, permutations
from pathlib import Path
from statistics import mean

from .eden_matrix import SEEDS, recipe_id
from .eden_qkv_source import OPERANDS, ROLES, source_hash
from .report_eden_matrix import write
from .run_eden_matrix import checked, match

STUDIES = {"operands": ("xw", OPERANDS), "roles": ("qkv", ROLES)}
METRICS = ("loss", "accuracy_pp", "common_loss", "common_accuracy_pp")


def label(switches, axes, baseline):
    return "".join(k for k in axes if k in switches) or baseline


def effects(values, axes, baseline):
    """Changes in a single scalar metric per seed, positive for increases."""
    if len(set(axes)) != len(axes) or len(values) != 2 ** len(axes):
        raise ValueError("Incomplete experiment")
    deltas = {k: [] for k in axes}
    for order in permutations(axes):
        last = values[baseline]
        for i, k in enumerate(order, 1):
            current = values[label(order[:i], axes, baseline)]
            deltas[k].append(current - last)
            last = current
    result = {"total": values[axes] - values[baseline]}
    for k, diffs in deltas.items():
        result[k] = mean(diffs)
        result[k + "_min"] = min(diffs)
        result[k + "_max"] = max(diffs)
    if abs(sum(result[k] for k in axes) - result["total"]) > 1e-10:
        raise ValueError("Inconsistent decomposition")
    for n in range(2, len(axes) + 1):
        for group in combinations(axes, n):
            # Unaveraged finite difference at the all-NVFP4 corner.
            result["interaction_" + "".join(group)] = sum(
                (-1) ** (n - i) * values[label(subset, axes, baseline)]
                for i in range(n + 1)
                for subset in combinations(group, i)
            )
    return result


def report(root, study):
    axes, arms = STUDIES[study]
    endpoints, records, rows = [], [], []
    identity = recipe_id(), source_hash()
    for seed in SEEDS:
        points = {}
        for arm in arms:
            p = root / arm / "dense32" / "muon" / f"fixed-{seed}.json"
            r = json.loads(p.read_text())
            if (
                (r["recipe_id"], r["source_hash"]) != identity
                or r["qkv_forward"] != arm
                or r["qkv_derivative"] != "nvfp4"
            ):
                raise ValueError(f"Different study in {p}")
            checked(r, "dense32", "muon", "fixed", seed)
            if records and records[0]["optim_recipe"] != r["optim_recipe"]:
                raise ValueError("Changed Muon recipe")
            records.append(r)
            end = r["records"][-1]
            points[arm] = {
                "loss": end["native"]["loss"],
                "accuracy_pp": 100 * end["native"]["accuracy"],
                "common_loss": end["common"]["loss"],
                "common_accuracy_pp": 100 * end["common"]["accuracy"],
            }
            endpoints.append(dict(seed=seed, arm=arm, **points[arm]))
        for metric in METRICS:
            v = {arm: p[metric] for arm, p in points.items()}
            rows.append(dict(seed=seed, metric=metric, **effects(v, axes, arms[0])))
    match(records)
    write(root, study + "_endpoints", endpoints)
    write(root, study + "_effects", rows)
    for arm in arms:
        print(
            arm,
            *[
                round(mean(p[k] for p in endpoints if p["arm"] == arm), 7)
                for k in METRICS
            ],
        )
    for metric in METRICS:
        print(
            metric,
            {
                k: round(mean(r[k] for r in rows if r["metric"] == metric), 7)
                for k in ("total", *axes)
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=STUDIES)
    args = parser.parse_args()
    report(args.root, args.study)
