"""Recheck matched runs of the lowest-error speed-qualified QKV policy."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from . import eden_neighbor, train_eden_neighbor
from .eden_matrix import recipe_id
from .report_eden_matrix import write
from .run_eden_matrix import checked, match
from .score_nvfp4_goal import score


def report(root):
    path = root / "neighbors.json"
    screen = json.loads(path.read_text())
    best = train_eden_neighbor.select(screen)
    timing = []
    for candidate in screen["rows"]:
        rows = list(score("proj_" + candidate["mode"], candidate))
        if [v["groups_at_target"] for v in rows[:2]] != candidate["passing"]:
            raise ValueError("Speed screen mismatch")
        timing.extend(rows)
    sha = hashlib.sha256(
        Path(train_eden_neighbor.__file__).read_bytes()
        + Path(eden_neighbor.__file__).read_bytes()
        + path.read_bytes()
    ).hexdigest()
    points, records = [], []
    identity = recipe_id()
    for seed in range(711, 717):
        row = {"seed": seed}
        for mode in ("original", best):
            r = json.loads(
                (
                    root / "training" / mode / "dense32" / "muon" / f"fixed-{seed}.json"
                ).read_text()
            )
            if (r["qkv_encoder"], r["recipe_id"], r["study_hash"]) != (
                mode,
                identity,
                sha,
            ):
                raise ValueError("Mismatched sources")
            checked(r, "dense32", "muon", "fixed", seed)
            records.append(r)
            if r["optim_recipe"] != records[0]["optim_recipe"]:
                raise ValueError("Changed optimizer")
            end = r["records"][-1]
            for k in ("native", "common"):
                row[mode + "_" + k + "_loss"] = end[k]["loss"]
                row[mode + "_" + k + "_acc_pp"] = 100 * end[k]["accuracy"]
            row[mode + "_allocated_gib"] = (
                max(t["peak_allocated"] for t in r["records"][2:]) / 2**30
            )
            row[mode + "_ktps"] = len(r["records"][2:]) / sum(
                1000 / t["tokens_per_second"] for t in r["records"][2:]
            )
        for field in (
            "native_loss",
            "native_acc_pp",
            "common_loss",
            "common_acc_pp",
            "allocated_gib",
            "ktps",
        ):
            row["delta_" + field] = row[best + "_" + field] - row["original_" + field]
        points.append(row)
    match(records)
    write(root, "neighbors_timing", timing)
    write(root, "neighbors_matched", points)
    for k in points[0]:
        vals = [p[k] for p in points]
        print(k, round(mean(vals), 7), round(stdev(vals), 7), sum(v < 0 for v in vals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
