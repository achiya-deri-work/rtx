"""Audit staged hybrid Muon training against the matching five-step controls."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from . import report_tail_precision as audit
from . import tail_head_hybrid as b
from . import view_tail_head_hybrid
from .report_nvfp4_tail import write
from .report_tail_head_muon import aggregate_effects
from .report_tail_split import group_means

study = b.study
MODES = ("five", *b.MODES)
LABELS = {"pre": "nv", "mx": "mx"}


def load(root, seed, arms):
    runs = {}
    for arm in arms:
        ref = b.control(root, arm, seed)
        runs[LABELS[arm] + "_five"] = ref
        for mode in b.MODES:
            r = json.loads(b.path(root, arm, mode, seed).read_text())
            b.validate(r, ref, mode)
            runs[LABELS[arm] + "_" + mode] = r
    if len({r["final"] for r in runs.values()}) != len(runs):
        raise ValueError("Reused weights")
    for r in runs.values():
        study.match(r, runs["nv_five"])
        for row in r["records"][1:]:
            if not (
                0 < row["grad_norm"] <= row["max_norm"] and 0 <= row["clip_rate"] <= 1
            ):
                raise ValueError("Bad gradient statistics")
            if not all(
                0 < row[k]["accuracy"] < 1 and 0 < row[k]["loss"] < 20
                for k in ("native", "common")
            ):
                raise ValueError("Bad held-out metric")
    return runs


def contrasts(v):
    formats = ("nv", "mx") if "mx_five" in v else ("nv",)
    if set(v) != {a + "_" + m for a in formats for m in MODES} or not all(
        map(isfinite, v.values())
    ):
        raise ValueError("Incomplete precision comparison")
    out = {}
    for a in formats:
        base, raw, matched = [v[a + "_" + m] for m in MODES]
        out[a + "_raw_effect"] = raw - base
        out[a + "_matched_effect"] = matched - base
        out[a + "_scale_effect"] = raw - matched
    if "mx" in formats:
        for m in MODES:
            out[m + "_gap"] = v["nv_" + m] - v["mx_" + m]
        for m in b.MODES:
            out[m + "_interaction"] = out[m + "_gap"] - out["five_gap"]
    return out


def report(root, nv_only=False):
    margins = b.h.tail_margins.check(root)
    dest = root / b.DEST
    if nv_only:
        dest = dest / "nv"
        dest.mkdir(exist_ok=True)
    seeds = []
    updates = []
    windows = []
    changes = []
    endpoints = {k: [] for k in MODES}
    for seed in study.SEEDS:
        runs = load(root, seed, ("pre",) if nv_only else b.ARMS)
        for name, r in runs.items():
            values = audit.scores(r)
            for k in ("steady_tps", "wall_s"):
                del values[k]
            seeds.append({"seed": seed, "arm": name, **values})
            if name.endswith("_five"):
                continue
            if not all(isfinite(t) for t in r["audit"].values()):
                raise ValueError("Nonfinite update audit")
            updates.append({"seed": seed, "arm": name, **r["audit"]})
        if not nv_only:
            for m in MODES:
                x, y = [audit.scores(runs[p + "_" + m]) for p in ("nv", "mx")]
                endpoints[m].append(
                    {k: x[k] - y[k] for k in ("native_loss", "native_accuracy")}
                )
        for step in range(500, 3001, 100):
            w = {a: audit.window(r, step) for a, r in runs.items()}
            for name, metrics in w.items():
                windows.append({"seed": seed, "arm": name, "step": step, **metrics})
            for metric in w["nv_five"]:
                effect = contrasts({k: v[metric] for k, v in w.items()})
                changes.append({"seed": seed, "step": step, "metric": metric, **effect})
    summary = list(group_means(seeds, ["arm"], list(seeds[0])[2:]))
    if not nv_only:
        bounds = [
            {"mode": k, **audit.bounds(rows, margins)} for k, rows in endpoints.items()
        ]
        write(dest / "bounds.csv", bounds)
    applied = []
    for x in group_means(updates, ["arm"], list(updates[0])[3:]):
        rows = [z for z in updates if z["arm"] == x["arm"]]
        x["max_shift"] = max(z["max_shift"] for z in rows)
        x["steps"] = sum(z["steps"] for z in rows)
        x["relative_change"] = mean(z["applied_rms"] / z["five_rms"] - 1 for z in rows)
        applied.append(x)
    for name, data in (
        ("summary", summary),
        ("seeds", seeds),
        ("updates", updates),
        ("applied", applied),
        ("windows", windows),
        ("curves", list(group_means(windows, ["arm", "step"], list(windows[0])[3:]))),
        ("effects", changes),
        ("means", list(aggregate_effects(changes))),
    ):
        write(dest / (name + ".csv"), data)
    if not nv_only:
        view_tail_head_hybrid.build(dest)
    for r in summary:
        print(
            r["arm"],
            r["late_native_loss"],
            r["late_native_accuracy"],
            r["late_common_loss"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--nv-only", action="store_true")
    a = p.parse_args()
    report(a.root, a.nv_only)
