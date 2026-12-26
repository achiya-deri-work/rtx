"""Audit the paired update diagnostics and summarize by logical matrix and stage."""

import argparse
import csv
import json
import math
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

ROLES = ("q", "k", "v", "o", "gate", "up", "down")
STAGES = (
    "raw",
    "clip",
    "momentum",
    "nesterov",
    "ns3",
    "ns5",
    "plain5",
    "master",
    "visible",
)
ARMS = ("001", "010", "011", "100", "101", "110", "111", "round")


def report(root):
    snapshots = []
    groups = defaultdict(list)
    files = sorted(root.glob("probe-*.json"))
    ids = set()
    columns = set(product(range(6), ROLES, STAGES))
    fp = sha256(
        Path(__file__).with_name("probe_projection_updates.py").read_bytes()
    ).hexdigest()
    for f in files:
        r = json.loads(f.read_text())
        seed, origin, step = r["seed"], r["origin"], r["step"]
        key = (seed, origin, step)
        if key in ids or r["probe"] != fp:
            raise ValueError("Duplicate snapshot or mixed probe versions")
        ids.add(key)
        snapshots.append(
            {
                "seed": seed,
                "origin": origin,
                "step": step,
                "master_hash": r["state"],
                "probe": fp,
                **{
                    f"{kind}_{k}": v
                    for kind, values in r["checked"].items()
                    for k, v in values.items()
                },
            }
        )
        combos = set(product(range(4), ARMS)) | {(j, "batch") for j in range(1, 4)}
        for j, arm, loss, norm, rows in r["rows"]:
            if (j, arm) not in combos or not (
                0 < loss < math.inf and 0 < norm < math.inf
            ):
                raise ValueError("Unexpected batch, intervention or loss")
            combos.remove((j, arm))
            if len(rows) != len(columns) or {tuple(row[:3]) for row in rows} != columns:
                raise ValueError("Missing logical matrices")
            for layer, role, stage, err, a, b, dot in rows:
                if not (
                    0 <= err < math.inf
                    and 0 < a < math.inf
                    and 0 < b < math.inf
                    and abs(dot) <= a * b * 1.0001
                ):
                    raise ValueError("Invalid norm or cosine")
                metric = (err / a, dot / (a * b), b / a)
                for label in (role, "attention" if role in ROLES[:4] else "mlp"):
                    groups[step, label, arm, stage].append(metric)
                    if label == "attention":
                        groups[step, origin + "_origin", arm, stage].append(metric)
        if combos:
            raise ValueError("Missing comparisons")
    if ids != set(product((711, 712), ("mx", "base"), (600, 2800))):
        raise ValueError("Missing trained states")
    rows = []
    for (step, role, arm, stage), values in sorted(groups.items()):
        err, cos, ratio = zip(*values, strict=True)
        rows.append(
            {
                "step": step,
                "role": role,
                "arm": arm,
                "stage": stage,
                "matrices": len(err),
                "median_relative_l2": median(err),
                "median_cosine": median(cos),
                "median_norm_ratio": median(ratio),
            }
        )
    for name, table in [("snapshots", snapshots), ("updates", rows)]:
        with (root / (name + ".csv")).open("w") as out:
            w = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
