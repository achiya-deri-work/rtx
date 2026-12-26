"""Audit the QK/V/O correction factorial and attribute quality differences by seed."""

import argparse
import csv
import json
from itertools import combinations, permutations
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from . import muon_selective_correction as experiment
from . import train_muon_forward as job
from .report_eden_duration import quality
from .report_eden_matrix import write
from .report_muon_forward import contrasts, endpoint

ROLES = ("qk", "v", "o")
# Bit i enables the corresponding group, ordered as in the QKV weight.
CELLS = ("base", "qk", "v", "qkv", "o", "qko", "vo", "both")
MEASURES = (
    "loss",
    "late_loss",
    "common_loss",
    "late_common_loss",
    "accuracy_pp",
    "late_accuracy_pp",
)


def effects(values):
    """Loss/accuracy changes, always enabled minus disabled."""
    if set(values) != set(CELLS):
        raise ValueError("Incomplete QK/V/O factorial")
    y = [values[k] for k in CELLS]
    result = {}
    contributions = [[] for _ in ROLES]
    for order in permutations(range(3)):
        start = 0
        for i in order:
            end = start | (1 << i)
            contributions[i].append(y[end] - y[start])
            start = end
    if not isclose(sum(map(mean, contributions)), y[7] - y[0], abs_tol=1e-12):
        raise ValueError("Incomplete attribution")
    for i, role in enumerate(ROLES):
        bit = 1 << i
        result[("marginal", role)] = mean(
            y[k | bit] - y[k] for k in range(8) if not k & bit
        )
        result[("attribution", role)] = mean(contributions[i])
    for i, j in combinations(range(3), 2):
        a, b = 1 << i, 1 << j
        result[("interaction", ROLES[i] + "+" + ROLES[j])] = mean(
            y[k | a | b] - y[k | a] - y[k | b] + y[k]
            for k in range(8)
            if not k & (a | b)
        )
    return result


def collect(root):
    with (root / "endpoints.csv").open() as f:
        original = {
            (r["arm"], int(r["seed"])): r["state_hash"] for r in csv.DictReader(f)
        }
    records = {}
    devices = {}
    for seed in job.study.SEEDS:
        by_arm = {
            "mx": job.control(root, "mx", seed),
            "base": job.control(root, "base", seed),
            "both": job.train(root, "both", seed, report=True),
        }
        for arm, r in by_arm.items():
            if original[arm, seed] != r["state_hash"]:
                raise ValueError("Changed endpoint for " + arm)
        for arm in experiment.MODES:
            by_arm[arm] = experiment.run(root, arm, seed, report=True)
        job.study.match(list(by_arm.values()))
        for arm, r in by_arm.items():
            if r["board_hash"] != devices.setdefault(seed % 2, r["board_hash"]):
                raise ValueError("Different hardware in pair")
            if arm != "mx" and r["rng_hash"] != by_arm["base"]["rng_hash"]:
                raise ValueError("Changed NVFP4 draw count")
            if r["optim_recipe"] != by_arm["base"]["optim_recipe"]:
                raise ValueError("Changed Muon policy")
            records[arm, seed] = r
    if len(set(devices.values())) != 2:
        raise ValueError("Expected two HOME boards")
    if len({r["state_hash"] for r in records.values()}) != len(records):
        raise ValueError("Duplicate trained states")
    return records


def report(root):
    _, limits = job.study.controls(job.HISTORY)
    records = collect(root)
    dst = root / "selective"
    dst.mkdir(exist_ok=True)
    scores = {}
    endpoints = []
    trace = []
    for (arm, seed), r in records.items():
        row = endpoint(r)
        scores.setdefault(arm, {})[seed] = row
        endpoints.append(
            {"arm": arm, "seed": seed, **row, "state_hash": r["state_hash"]}
        )
        trace.extend(
            {"arm": arm, "seed": seed, "step": item["step"], **quality(item)}
            for item in r["records"]
        )
    summary = []
    pairs = []
    for arm, rows in scores.items():
        if arm == "mx":
            products = ""
        else:
            mask = CELLS.index(arm)
            products = 1 + sum(
                len(role) / 2 for i, role in enumerate(ROLES) if mask & (1 << i)
            )
        metrics = {
            k: mean(row[k] for row in rows.values()) for k in next(iter(rows.values()))
        }
        summary.append(
            {"arm": arm, "relative_projection_products": products, **metrics}
        )
        for ref in ("base", "both", "mx"):
            if arm == ref:
                continue
            diff = contrasts(rows, scores[ref], limits)
            if ref != "mx":
                diff["clears_screen"] = ""
            worst = max(rows, key=lambda s: rows[s]["loss"] - scores[ref][s]["loss"])
            pairs.append(
                {
                    "arm": arm,
                    "control": ref,
                    **diff,
                    "worst_seed": worst,
                    "worst_delta": rows[worst]["loss"] - scores[ref][worst]["loss"],
                }
            )
    factors = []
    for metric in MEASURES:
        samples = {
            s: effects({arm: scores[arm][s][metric] for arm in CELLS})
            for s in job.study.SEEDS
        }
        for kind, role in next(iter(samples.values())):
            vals = {str(s): r[kind, role] for s, r in samples.items()}
            factors.append(
                {
                    "metric": metric,
                    "effect": kind,
                    "role": role,
                    **vals,
                    "mean": mean(vals.values()),
                    "sd": stdev(vals.values()),
                }
            )
    for name, table in (
        ("summary", summary),
        ("paired", pairs),
        ("endpoints", endpoints),
        ("effects", factors),
        ("trajectory", trace),
    ):
        write(dst, name, table)
    html = Path(__file__).with_name("selective_correction.html").read_text()
    work = {row["arm"]: row["relative_projection_products"] for row in summary}
    html = html.replace("__WORK__", json.dumps(work)).replace(
        "__TRACES__", json.dumps(trace, allow_nan=False, separators=(",", ":"))
    )
    (dst / "index.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=job.ROOT)
    with job.saved.recipe():
        report(parser.parse_args().root)
