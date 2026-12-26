"""Matched effects of changing the projections and SiTU precision independently."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .eden_factorial import (
    CROSSES,
    MODELS,
    OPTIMIZERS,
    SEEDS,
    STEPS,
    controls,
    path,
    validate,
)
from .report_eden_duration import METRICS, quality
from .report_eden_matrix import curve, interpolate, write
from .run_eden_matrix import match

CELLS = ("mx", "projection", "situ", "fixed")
LATE = tuple(range(STEPS - 400, STEPS + 1, 100))


def contrasts(values):
    """Conditional precision switches, plus the averaged attribution of the gap."""
    m, p, s, f = (values[k] for k in CELLS)
    return {
        "projection_at_mx": p - m,
        "projection_at_nv": f - s,
        "situ_at_mx": s - m,
        "situ_at_nv": f - p,
        "projection_mean": ((p - m) + (f - s)) / 2,
        "situ_mean": ((s - m) + (f - p)) / 2,
        "interaction": (f - s) - (p - m),
        "joint": f - m,
    }


def audit(base, root, model, opt):
    arms, threshold = controls(base, model, opt)
    reference = arms["mx"] + arms["fixed"]
    for case, (proj, _) in CROSSES.items():
        arms[case] = []
        for seed in SEEDS:
            src = path(root / case, model, opt, proj, seed)
            item = json.loads(src.read_text())
            arms[case].append(validate(item, model, opt, case, seed, reference))
    match([r for cell in CELLS for r in arms[cell]])
    for cell in CELLS:
        for record in arms[cell]:
            if "out_proj_schedule" in record:
                raise ValueError("Unexpected change in projection schedule")
            rows = record["records"]
            if any(not 0 <= row["clipped"] <= 100 for row in rows[1:]):
                raise ValueError("Invalid clip count")
    return arms, threshold


def shared_time(arms):
    curves = {k: curve(arms[k]) for k in CELLS}
    result = {}
    for offset, step in enumerate(LATE, start=-len(LATE)):
        if any(c[offset][1] != step for c in curves.values()):
            raise ValueError("Unexpected terminal interval")
        horizon = min(c[offset][0] for c in curves.values())
        result[step] = {}
        for cell, c in curves.items():
            count, loss, acc = interpolate(c, horizon)
            result[step][cell] = {
                "seconds": horizon,
                "update": count,
                "loss": loss,
                "accuracy_pp": acc,
            }
    return result


def summarize(samples):
    if len(samples) != len(SEEDS) or {z["seed"] for z in samples} != set(SEEDS):
        raise ValueError("Expected all paired seeds")
    return {key: mean(s[key] for s in samples) for key in samples[0] if key != "seed"}


def pair_limit(samples, key):
    sign = 1 if key.endswith("loss") else -1
    data = [s[key] for s in samples]
    if len(data) != 3:
        raise ValueError("Expected three seeds")
    return mean(data) + sign * 2.919986 * stdev(data) / 3**0.5


def effects(arms):
    for i, seed in enumerate(SEEDS):
        records = {k: arms[k][i] for k in CELLS}
        timed = shared_time(records)
        points = {k: [quality(row) for row in r["records"]] for k, r in records.items()}
        for j, point in enumerate(records["mx"]["records"]):
            for metric in METRICS:
                values = {k: pts[j][metric] for k, pts in points.items()}
                yield dict(
                    seed=seed,
                    window=str(point["step"]),
                    metric=metric,
                    **values,
                    **contrasts(values),
                )
        for window in ("late", "time", "time_late"):
            for metric in METRICS:
                if window == "late":
                    values = {
                        k: mean(row[metric] for row in pts[-len(LATE) :])
                        for k, pts in points.items()
                    }
                elif metric.startswith("common"):
                    continue
                else:
                    steps = LATE if window == "time_late" else [STEPS]
                    values = {
                        k: mean(timed[j][k][metric] for j in steps) for k in CELLS
                    }
                yield dict(
                    seed=seed,
                    window=window,
                    metric=metric,
                    **values,
                    **contrasts(values),
                )


def resources(arms, cell):
    rows = []
    for i, seed in enumerate(SEEDS):
        runs = {k: arms[k][i] for k in CELLS}
        r = runs[cell]
        seconds = curve(r)[-1][0]
        native = quality(r["records"][-1])
        control = quality(runs["mx"]["records"][-1])
        timed = shared_time(runs)[STEPS][cell]
        rows.append(
            dict(
                seed=seed,
                **native,
                **{"delta_" + k: native[k] - control[k] for k in METRICS},
                ktps=(r["steps"] - 100) * r["seq"] * r["batch"] / seconds / 1e3,
                speedup=curve(runs["mx"])[-1][0] / seconds,
                peak_gib=max(row["peak_allocated"] for row in r["records"][2:]) / 2**30,
                clipped_pct=100
                * sum(row["clipped"] for row in r["records"][1:])
                / STEPS,
                max_grad=max(row["grad_norm_max"] for row in r["records"][1:]),
                time_step=timed["update"],
                time_seconds=timed["seconds"],
                **{
                    k + "_amax": r["records"][-1][k + "_range"]["amax"]
                    for k in ("qkv", "out")
                },
            )
        )
    return rows


def group(base, root, model, opt):
    arms, threshold = audit(base, root, model, opt)
    meta = {"model": model, "optimizer": opt}
    result = {"seeds": [], "summary": [], "effects": [], "trajectory": []}
    by_window = {}
    for row in effects(arms):
        result["trajectory"].append({**meta, **row})
        key = row["window"], row["metric"]
        by_window.setdefault(key, []).append(
            {k: v for k, v in row.items() if k not in ("window", "metric")}
        )
    for (window, metric), samples in by_window.items():
        aggregate = summarize(samples)
        for field in contrasts(dict.fromkeys(CELLS, 0)):
            aggregate["sd_" + field] = stdev(r[field] for r in samples)
        result["effects"].append(
            dict(**meta, window=window, metric=metric, **aggregate)
        )
    for cell in CELLS:
        samples = resources(arms, cell)
        result["seeds"].extend(dict(**meta, cell=cell, **r) for r in samples)
        item = summarize(samples)
        for metric in ("loss", "accuracy_pp"):
            item["limit_" + metric] = pair_limit(samples, "delta_" + metric)
            item["margin_" + metric] = threshold[metric]
        item["within"] = (
            None
            if cell == "mx"
            else (
                item["limit_loss"] < threshold["loss"]
                and item["limit_accuracy_pp"] > -threshold["accuracy_pp"]
            )
        )
        result["summary"].append(dict(**meta, cell=cell, **item))
    return result


def report(base, root):
    tables = {}
    for model in MODELS:
        for opt in OPTIMIZERS:
            data = group(base, root, model, opt)
            for k, rows in data.items():
                tables.setdefault(k, []).extend(rows)
            for row in data["summary"]:
                print(
                    model,
                    opt,
                    row["cell"],
                    *(
                        round(row[k], 6)
                        for k in ("delta_loss", "delta_accuracy_pp", "speedup")
                    ),
                    row["within"],
                )
    for name, rows in tables.items():
        write(root, name, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    report(a.base, a.root)
