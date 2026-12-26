"""Recompute H128 producer results from every paired timing group."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .score_nvfp4_goal import quantile


def collect(path):
    data = json.loads(path.read_text())
    for r in data["rows"]:
        e, c, k, d, h = r["shape"]
        base = {
            "file": path.name,
            "optimizer": r["optimizer"],
            "experts": e,
            "capacity": c,
            "k": k,
            "d": d,
            "h": h,
            "tokens": e * c // k,
            "summary_bytes": r["summary_bytes"],
            "mode": "joint"
            if r.get("joint")
            else "block"
            if r.get("compact")
            else "warp",
            "gate_unroll": r.get("gate_unroll") or "default",
            "weights_first": r["nv"]["weights_first"],
            "intervening_bytes": r.get("intervening_bytes", 0),
            "observations": 16,
            "updates_per_observation": r["repeats"],
        }
        for left in ("nv", "mx"):
            pair = r[left + "_vs_publish"]
            groups = pair["groups"]
            if len(groups) != 4 or any(len(a) != 4 for g in groups for a in g.values()):
                raise ValueError("Expected four balanced groups")
            for j, phase in enumerate(data["phases"]):
                row = dict(base, control=left, phase=phase)
                ratios = [
                    median(a[j] for a in g[left]) / median(b[j] for b in g["publish"])
                    for g in groups
                ]
                speed = 1 / median(1 / v for v in ratios)
                if not math.isclose(speed, pair["speedup"][j]):
                    raise ValueError("Inconsistent stored ratio")
                for name in (left, "publish"):
                    samples = [1000 * a[j] for g in groups for a in g[name]]
                    side = "control" if name == left else "trial"
                    for q in (50, 95, 99):
                        row[f"{side}_p{q}_us"] = round(quantile(samples, q / 100), 3)
                gate = 1.35 if left == "mx" and j < 2 else 1
                yield dict(
                    row,
                    speedup=round(speed, 6),
                    slowest=round(min(ratios), 6),
                    fastest=round(max(ratios), 6),
                    threshold=gate,
                    groups_at_threshold=sum(v >= gate for v in ratios),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    a = p.parse_args()
    rows = [row for path in a.inputs for row in collect(path)]
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
