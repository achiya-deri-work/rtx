"""Per-seed learning, common-precision readouts and steady training speed."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .eden_duration import ARMS, MODELS, STEPS, load
from .eden_matrix import OPTIMIZERS, SEEDS
from .report_eden_matrix import curve, interpolate, write
from .run_eden_matrix import margins, match

METRICS = ("loss", "accuracy_pp", "common_loss", "common_accuracy_pp")


def quality(point):
    return {
        "loss": point["native"]["loss"],
        "accuracy_pp": point["native"]["accuracy"] * 100,
        "common_loss": point["common"]["loss"],
        "common_accuracy_pp": point["common"]["accuracy"] * 100,
    }


def paired(mx, nv):
    match([mx, nv])
    if mx["seed"] != nv["seed"] or mx["optim_recipe"] != nv["optim_recipe"]:
        raise ValueError("Unpaired seed or optimizer")
    if (mx["projections"], nv["projections"]) != ARMS:
        raise ValueError("Expected MXFP8 control followed by NVFP4")
    rows = []
    for a, b in zip(mx["records"], nv["records"], strict=True):
        if a["step"] != b["step"]:
            raise ValueError("Inconsistent evaluation cadence")
        row = {"step": a["step"], "tokens": a["step"] * mx["batch"] * mx["seq"]}
        qa, qb = quality(a), quality(b)
        for key in METRICS:
            row["mx_" + key] = qa[key]
            row["nv_" + key] = qb[key]
            row["delta_" + key] = qb[key] - qa[key]
        rows.append(row)

    a, b = curve(mx), curve(nv)
    horizon = min(a[-1][0], b[-1][0])
    mstep, mloss, macc = interpolate(a, horizon)
    nstep, nloss, nacc = interpolate(b, horizon)
    stats = {
        "speedup": a[-1][0] / b[-1][0],
        "seconds_after_warmup": horizon,
        "mx_time_step": mstep,
        "nv_time_step": nstep,
        "equal_time_loss_gap": nloss - mloss,
        "equal_time_accuracy_gap_pp": nacc - macc,
    }
    # Five checkpoints within each seed remain one independent observation.
    # Only interpolate to durations for which both runs have measurements.
    gaps = []
    for left, right in zip(a[-5:], b[-5:], strict=True):
        t = min(left[0], right[0])
        m = interpolate(a, t)
        n = interpolate(b, t)
        gaps.append((n[1] - m[1], n[2] - m[2]))
    stats["late_time_loss_gap"] = mean(x[0] for x in gaps)
    stats["late_time_accuracy_gap_pp"] = mean(x[1] for x in gaps)
    for arm, run, t in (("mx", mx, a), ("nv", nv, b)):
        checkpoints = run["records"]
        if any(not 0 <= point["clipped"] <= 100 for point in checkpoints[1:]):
            raise ValueError("Invalid clipping count")
        stats[arm + "_ktps"] = (
            (run["steps"] - 100) * run["batch"] * run["seq"] / t[-1][0] / 1000
        )
        stats[arm + "_peak_gib"] = (
            max(point["peak_allocated"] for point in checkpoints[2:]) / 2**30
        )
        stats[arm + "_clipped_pct"] = (
            100 * sum(point["clipped"] for point in checkpoints[1:]) / run["steps"]
        )
        stats[arm + "_peak_grad"] = max(
            point["grad_norm_max"] for point in checkpoints[1:]
        )
    early = next(row for row in rows if row["step"] == 600)
    for key in METRICS:
        for prefix in ("mx_", "nv_", "delta_"):
            stats[prefix + key] = rows[-1][prefix + key]
        stats["early_delta_" + key] = early["delta_" + key]
        stats["late_delta_" + key] = mean(r["delta_" + key] for r in rows[-5:])
    return rows, stats


def summarize(rows, gate):
    if len(rows) != 3 or {row["seed"] for row in rows} != set(SEEDS):
        raise ValueError("Expected all three distinct paired seeds")
    out = {k: rows[0][k] for k in ("model", "optimizer")}
    out.update(
        {k: mean(row[k] for row in rows) for k in rows[0] if k not in (*out, "seed")}
    )
    for key in METRICS:
        deltas = [row["delta_" + key] for row in rows]
        sign = 1 if "loss" in key else -1
        out["sd_" + key] = stdev(deltas)
        out["limit_" + key] = mean(deltas) + sign * 2.919986 * stdev(
            deltas
        ) / math.sqrt(len(deltas))
        out["wins_" + key] = sum(sign * d < 0 for d in deltas)
    out["margin_loss"] = gate["loss"]
    out["margin_accuracy_pp"] = gate["accuracy_pp"]
    out["within"] = (
        out["limit_loss"] < gate["loss"]
        and out["limit_accuracy_pp"] > -gate["accuracy_pp"]
    )
    return out


def group(root, name, opt):
    controls = [load(root, name, opt, "mx", seed) for seed in SEEDS]
    gate = json.loads((root / name / opt / "margins.json").read_text())
    if gate != margins(controls):
        raise ValueError("Control thresholds do not match the registered endpoints")
    candidates = [load(root, name, opt, "fixed", seed) for seed in SEEDS]
    match(controls + candidates)
    rows, trajectory = [], []
    for a, b in zip(controls, candidates, strict=True):
        meta = {"model": name, "optimizer": opt, "seed": a["seed"]}
        points, stats = paired(a, b)
        trajectory.extend({**meta, **point} for point in points)
        rows.append({**meta, **stats})
    return summarize(rows, gate), rows, trajectory


def report(root):
    totals, seeds, curves = [], [], []
    for name in MODELS:
        for opt in OPTIMIZERS:
            overall, paired_rows, points = group(root, name, opt)
            totals.append(overall)
            seeds.extend(paired_rows)
            curves.extend(points)
            print(
                name,
                opt,
                *(
                    round(overall[k], 6)
                    for k in (
                        "early_delta_loss",
                        "delta_loss",
                        "delta_common_loss",
                        "equal_time_loss_gap",
                        "speedup",
                    )
                ),
                overall["within"],
            )
    if any(row["step"] > STEPS for row in curves):
        raise ValueError("Invalid training horizon")
    for key, data in (("summary", totals), ("pairs", seeds), ("trajectory", curves)):
        write(root, key, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
