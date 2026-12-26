"""Compare one-pass Hadamard × scale policy on paired four-seed validation records."""

import argparse
import csv
import json
from hashlib import sha256
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median, stdev

from . import probe_muon_hadamard as probe
from . import train_muon_forward as job
from . import train_muon_hadamard as fit
from .report_eden_duration import quality
from .report_eden_matrix import write
from .report_muon_forward import contrasts, endpoint


def compare(scores):
    effects = []
    for metric in (
        "loss",
        "late_loss",
        "accuracy_pp",
        "common_loss",
        "late_common_loss",
    ):
        groups = {}
        for seed in job.study.SEEDS:
            val = {arm: r[seed][metric] for arm, r in scores.items()}
            delta = {
                "rotation_46": val["r128_46"] - val["base"],
                "rotation_eden": val["r128_eden"] - val["eden"],
                "rotation_sr": val["r128_sr"] - val["sr"],
                "rounding_plain": val["sr"] - val["eden"],
                "rounding_rotated": val["r128_sr"] - val["r128_eden"],
            }
            for policy in ("eden", "sr"):
                delta[policy + "_interaction"] = (
                    delta["rotation_" + policy] - delta["rotation_46"]
                )
            for name, v in delta.items():
                groups.setdefault(name, {})[str(seed)] = v
        for name, row in groups.items():
            ds = row.values()
            mu, sd = mean(ds), stdev(ds)
            # Descriptive two-sided 95% interval, df=3. No multiple testing adjustment.
            half = 3.182446 * sd / sqrt(len(row))
            effects.append(
                {
                    "metric": metric,
                    "effect": name,
                    **row,
                    "mean": mu,
                    "sd": sd,
                    "lower": mu - half,
                    "upper": mu + half,
                }
            )
    return effects


def report(root):
    _, limits = job.study.controls(job.HISTORY)
    with (job.ROOT / "endpoints.csv").open() as f:
        old = {(r["arm"], int(r["seed"])): r["state_hash"] for r in csv.DictReader(f)}
    scores = {}
    devices = {}
    results = []
    traces = []
    for seed in job.study.SEEDS:
        runs = {k: job.control(job.ROOT, k, seed) for k in ("base", "mx")}
        runs["both"] = job.train(job.ROOT, "both", seed, report=True)
        for k, r in runs.items():
            if r["state_hash"] != old[k, seed]:
                raise ValueError("Mismatched archived control")
        for mode in fit.MODES:
            runs[mode] = fit.run(root, mode, seed, report=True)
        job.study.match(list(runs.values()))
        for arm, r in runs.items():
            if devices.setdefault(seed % 2, r["board_hash"]) != r["board_hash"]:
                raise ValueError("Device changed")
            if r["optim_recipe"] != runs["base"]["optim_recipe"]:
                raise ValueError("Changed optimizer")
            key = {"seed": seed, "arm": arm}
            row = endpoint(r)
            scores.setdefault(arm, {})[seed] = row
            results.append(
                {
                    **key,
                    **row,
                    "peak_mib": max(v["peak_allocated"] for v in r["records"][1:])
                    / 2**20,
                    "state_hash": r["state_hash"],
                }
            )
            traces.extend(
                {**key, "step": v["step"], **quality(v)} for v in r["records"]
            )
    if len(set(devices.values())) != 2 or len(
        {r["state_hash"] for r in results}
    ) != len(results):
        raise ValueError("Incomplete or duplicate training")
    comparisons = []
    averages = []
    for arm, rows in scores.items():
        averages.append(
            {
                "arm": arm,
                **{
                    k: mean(v[k] for v in rows.values())
                    for k in next(iter(rows.values()))
                },
            }
        )
        for baseline in ("base", "mx", "r128_46"):
            if baseline != arm:
                diff = contrasts(rows, scores[baseline], limits)
                if baseline != "mx":
                    diff["clears_screen"] = ""
                comparisons.append({"arm": arm, "control": baseline, **diff})
    for name, data in (
        ("summary", averages),
        ("paired", comparisons),
        ("effects", compare(scores)),
        ("endpoints", results),
        ("trajectory", traces),
    ):
        write(root, name, data)
    return devices


def timing(root, devices):
    rows = []
    scores = []
    with (job.BASE / "updates/snapshots.csv").open() as f:
        hashes = {
            int(r["seed"]): r["master_hash"]
            for r in csv.DictReader(f)
            if r["origin"] == "base" and r["step"] == "2800"
        }
    for i in (0, 1):
        data = json.loads((root / f"probe{i}.json").read_text())
        seed = 711 + i
        if (
            data["seed"] != seed
            or data["state"]["master_hash"] != hashes[seed]
            or data["board"] != devices[seed % 2]
            or data["reverse"] != bool(i)
            or data["source"] != fit.source()
            or tuple(data["orders"]) != probe.ORDERS
            or data["replays"] != probe.REPS
            or data["script"] != sha256(Path(probe.__file__).read_bytes()).hexdigest()
            or data["key_schedule"] != fit.schedule(seed)[-1]
        ):
            raise ValueError("Different timing source, device or checkpoint")
        for arm in probe.MODES:
            stats = data["scores"][arm]
            if [(s["layer"], s["role"]) for s in stats] != [
                (l, k) for l in range(6) for k in "qkvo"
            ]:
                raise ValueError("Missing layer or role")
            for role in ("q", "k", "v", "o", "all"):
                entries = [r for r in stats if role in ("all", r["role"])]
                signal = sum(r["signal2"] for r in entries)
                scores.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "role": role,
                        "relative_l2": sqrt(sum(r["error2"] for r in entries) / signal),
                        "gain_error": sum(r["dot_error"] for r in entries) / signal,
                    }
                )
            if arm == "base":
                continue
            obs = [v for v in data["samples"] if v["pair"] == arm]
            order = [
                (g, j, arm if (c == "B") ^ bool(i) else "base")
                for g, seq in enumerate(probe.ORDERS)
                for j, c in enumerate(seq)
            ]
            if [(v["group"], v["slot"], v["mode"]) for v in obs] != order or any(
                not v["us"] > 0 for v in obs
            ):
                raise ValueError("Missing sample or invalid order")

            def samples(k, g=None, obs=obs):
                return [
                    v["us"]
                    for v in obs
                    if v["mode"] == k and (g is None or v["group"] == g)
                ]

            ratios = [
                median(samples(arm, g)) / median(samples("base", g)) for g in range(4)
            ]
            if not isclose(median(ratios), data["stats"][arm]["cost"]):
                raise ValueError("Wrong cost")
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "cost": median(ratios),
                    "min_cost": min(ratios),
                    "max_cost": max(ratios),
                    "control_us": median(samples("base")),
                    **{k + "_us": v for k, v in probe.summary(samples(arm)).items()},
                }
            )
    write(root, "timing", rows)
    write(root, "distortion", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=fit.ROOT)
    p.add_argument("--timing", action="store_true")
    a = p.parse_args()
    with job.saved.recipe():
        devices = report(a.root)
        if a.timing:
            timing(a.root, devices)
