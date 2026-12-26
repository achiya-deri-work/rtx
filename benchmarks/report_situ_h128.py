"""Rebuild the H128 refresh comparison without promoting experiments to coverage."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .score_nvfp4_goal import quantile, score


def snapshots(rows):
    for row in rows:
        g = row["groups"]
        if [x["order"] for x in g] != ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]:
            raise ValueError("Incomplete paired measurement")
        a, b = (row["allocations_bytes"][arm] for arm in "AB")
        if a["retained"] != b["retained"]:
            raise ValueError("Packed storage changed")
        ratios = [median(x["A"]) / median(x["B"]) for x in g]
        gain = 1 / median(1 / t for t in ratios)
        if abs(gain - row["speedup"]) > 1e-6:
            raise ValueError("Different setup ratio")
        for arm, label in (("A", "both"), ("B", "forward")):
            if any(len(x[arm]) != 4 for x in g):
                raise ValueError("Wrong group size")
            info = {
                "experts": row["experts"],
                "width": row["width"],
                "layouts": label,
                "peak_bytes": row["allocations_bytes"][arm]["peak"],
                "retained_bytes": a["retained"],
                "gpu_gain": round(gain, 5) if arm == "B" else None,
                "gpu_groups_faster": sum(x > 1 for x in ratios) if arm == "B" else None,
            }
            for name, s in (
                ("gpu", [t for x in g for t in x[arm]]),
                ("wall", row["setup_wall_ms"][arm]),
            ):
                info[name + "_samples"] = len(s)
                for p in (50, 95, 99):
                    info[f"{name}_p{p}_us"] = round(1000 * quantile(s, p / 100), 3)
            yield info


def write(target, rows):
    data = list(rows)
    if not data:
        raise ValueError("Empty report")
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def report(root):
    write(
        root / "snapshot.csv",
        snapshots(json.loads((root / "snapshot.json").read_text())),
    )
    rows = []
    for label in ("dynamic", "fixed"):
        for entry in json.loads((root / f"{label}.json").read_text()):
            if entry["fixed"] != (label == "fixed"):
                raise ValueError("Mixed weight scaling policies")
            rows.extend(score(label, entry))
    write(root / "deferred_vs_mx.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path("docs/nvfp4_goal/h128_refresh")
    )
    report(parser.parse_args().root)
