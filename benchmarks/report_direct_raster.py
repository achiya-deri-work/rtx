"""Verify both direct projection sweeps and report per-direction timing."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from .compare_situ_mx import ORDERS, speed
from .qualify_direct_raster import mx_plans

ROOT = Path("docs/nvfp4_goal/training_tuning/full_n")


def summarize(r, gpu, m, n):
    if (
        r["m"],
        r["n"],
        r["d"],
        r["cache_trials"],
        r["reverse"],
        r["replays_per_sample"],
    ) != (m, n, 512, 0, bool(gpu), 12):
        raise ValueError("Shape, cache or replay mismatch")
    for arm in ("mx", "nv"):
        trials = r["trials"][arm]
        if (
            len(trials) != 8
            or len({json.dumps(t["config"], sort_keys=True) for t in trials}) != 8
        ):
            raise ValueError("Expected eight distinct schedules")
        if any(
            len(t["ms"]) not in ((7, 14) if arm == "nv" else (7,))
            or any(not isfinite(v) or v <= 0 for v in t["ms"])
            for t in trials
        ):
            raise ValueError("Bad trial times")
        winner = r.get("original_nv", r[arm]) if arm == "nv" else r[arm]
        if min(trials, key=lambda t: median(t["ms"]))["config"] != winner:
            raise ValueError("Wrong schedule")
        if len(r["errors"][arm]) != 3 or not all(
            0.85 < c <= 1.001 and 0 <= e < 0.6 for c, e in r["errors"][arm]
        ):
            raise ValueError("Failed FP32 screen")
    if [t["config"] for t in r["trials"]["mx"]] != mx_plans():
        raise ValueError("Wrong MXFP8 search")
    labels = ("nv", "mx") if gpu else ("mx", "nv")
    for group, order in zip(r["groups"], ORDERS, strict=True):
        if [row[0] for row in group] != [
            labels[int(letter == "B")] for letter in order
        ]:
            raise ValueError("Invalid interleaving")
        if not all(
            min(f, b) > 0 and abs(f + b - total) < 1e-6 for _, f, b, total in group
        ):
            raise ValueError("Invalid timings")
    ratios, gain = speed(r["groups"])
    if ratios != r["ratios"] or gain != r["speedup"]:
        raise ValueError("Invalid ratios")
    row = {
        "gpu": gpu,
        "tokens": m,
        "out": n,
        "schedule": "deferred" if "original_nv" in r else "winner",
        "fwd": r["nv"]["fwd"],
        "prepack": r["nv"]["prepack"],
    }
    for i, phase in enumerate(("forward", "backward", "joint")):
        row[phase] = round(gain[i], 5)
        row[phase + "_min"] = round(min(g[i] for g in ratios), 5)
        for arm in labels:
            times = [v[i + 1] for group in r["groups"] for v in group if v[0] == arm]
            if median(times) != r["ms"][arm][i]:
                raise ValueError("Wrong phase median")
            for p, value in zip(
                (50, 95, 99), np.percentile(times, [50, 95, 99]), strict=True
            ):
                row[f"{arm}_{phase}_p{p}_us"] = round(value * 1000, 4)
    row["pass"] = all(f >= 1.35 and b >= 1.20 for f, b, _ in ratios)
    return row


def report(root):
    rows = []
    for n in (1536, 512):
        for m in (8192, 16384, 32768):
            for gpu in (0, 1):
                r = json.loads((root / f"gpu{gpu}-{m}-{n}.json").read_text())
                s = summarize(r, gpu, m, n)
                print(
                    gpu,
                    m,
                    n,
                    s["fwd"],
                    s["prepack"],
                    *(
                        s[k]
                        for k in (
                            "forward",
                            "backward",
                            "joint",
                            "forward_min",
                            "backward_min",
                            "pass",
                        )
                    ),
                )
                rows.append(s)
                if r["nv"]["prepack"]:
                    alt = json.loads(
                        (root / f"gpu{gpu}-{m}-{n}-deferred.json").read_text()
                    )
                    if (
                        alt["original_nv"] != r["nv"]
                        or alt["nv"] != r["nv"] | {"prepack": False}
                        or any(
                            alt[k] != r[k]
                            for k in ("context", "trials", "mx", "torch", "device")
                        )
                    ):
                        raise ValueError("Deferred control changed other settings")
                    rows.append(summarize(alt, gpu, m, n))
    with (root / "timings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    report(p.parse_args().root)
