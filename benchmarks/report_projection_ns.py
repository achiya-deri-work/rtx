"""Compare both projection precisions at equal steps and a common four-arm time."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from . import projection_ns_study as ns
from .report_eden_matrix import curve, interpolate, write


def report(out, history, old):
    ns.run(out, history, old, None, None)
    endpoints = []
    for seed in ns.study.SEEDS:
        control_root = old if seed in ns.study.SEEDS[:2] else out / "ns5"
        runs = {}
        for mode in ("mx", "base"):
            runs[3, mode] = ns.candidate(out / "ns3", history, mode, seed, None, True)
            runs[5, mode] = ns.replay.run(
                control_root, history, mode, seed, None, True, True
            )
        curves = {k: curve(r) for k, r in runs.items()}
        times = [min(c[i][0] for c in curves.values()) for i in range(-5, 0)]
        for (depth, mode), r in runs.items():
            data = r["records"]
            c = curves[depth, mode]
            aligned = [interpolate(c, t) for t in times]
            endpoints.append(
                {
                    "seed": seed,
                    "ns": depth,
                    "projection": "mx" if mode == "mx" else "nv",
                    "loss": data[-1]["native"]["loss"],
                    "accuracy_pp": data[-1]["native"]["accuracy"] * 100,
                    "common_loss": data[-1]["common"]["loss"],
                    "late_loss": mean(x["native"]["loss"] for x in data[-5:]),
                    "time_horizon_s": times[-1],
                    "equal_time_step": aligned[-1][0],
                    "equal_time_loss": aligned[-1][1],
                    "equal_time_accuracy_pp": aligned[-1][2],
                    "late_time_loss": mean(a[1] for a in aligned),
                    "ktps": ns.replay.rate(r) / 1000,
                    "peak_gib": max(x["peak_allocated"] for x in data[2:]) / 2**30,
                    "clipped_pct": 100
                    * sum(x["clipped"] for x in data[1:])
                    / ns.study.STEPS,
                    "state_hash": r["state_hash"],
                    "rng_hash": r["rng_hash"],
                }
            )
    write(out, "endpoints", endpoints)
    summary = []
    for depth in (5, 3):
        for mode in ("mx", "nv"):
            subset = [
                r for r in endpoints if r["ns"] == depth and r["projection"] == mode
            ]
            row = {"ns": depth, "projection": mode}
            for k in subset[0]:
                if k not in ("seed", "ns", "projection", "state_hash", "rng_hash"):
                    row[k] = mean(x[k] for x in subset)
            summary.append(row)
    write(out, "means", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "history", "old"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    with ns.saved.recipe(), torch.no_grad():
        report(a.out, a.history, a.old)
