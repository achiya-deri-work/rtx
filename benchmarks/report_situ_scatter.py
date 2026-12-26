"""Reconcile interleaved SiTU scatter trials without mixing references or GPUs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .compare_situ_backward import ORDERS
from .score_nvfp4_goal import quantile


def score(report):
    baseline = report["A"]
    assert baseline in {"original", "mx"}
    frozen = report.get("mode", "frozen") == "frozen"
    for record in report["rows"]:
        groups = record["groups"]
        assert len(groups) == len(ORDERS)
        for i, phase in enumerate(
            ("forward",) if frozen else ("forward", "backward", "joint")
        ):
            ratios = []
            values = [[], []]
            for order, g in zip(ORDERS, groups, strict=True):
                if frozen:
                    assert g["order"] == order
                    a, b = g["A"], g["B"]
                else:
                    names = {baseline: "A", "grouped": "B"}
                    assert "".join(names[row[0]] for row in g) == order
                    a, b = (
                        [row[i + 1] for row in g if row[0] == name] for name in names
                    )
                assert len(a) == len(b) == 4 and min(*a, *b) > 0
                ratios.append(median(a) / median(b))
                values[0].extend(a)
                values[1].extend(b)
            central = 1 / median(1 / v for v in ratios)
            assert (
                abs(central - (record["speedup"] if frozen else record["speedup"][i]))
                < 1e-6
            )
            threshold = 1.35 if baseline == "mx" and phase != "joint" else 1
            result = {
                "gpu": report["device"],
                "control": baseline,
                "candidate": report["B"],
                "path": "frozen" if frozen else "training",
                "shape": "x".join(map(str, record["shape"])),
                "phase": phase,
                "speedup": round(central, 5),
                "min": round(min(ratios), 5),
                "max": round(max(ratios), 5),
                "threshold": threshold,
                "groups_at_threshold": sum(v >= threshold for v in ratios),
                "samples_per_arm": len(values[0]),
                "replays": report["replays"],
            }
            for key, ts in zip(("control", "candidate"), values, strict=True):
                for q in (50, 95, 99):
                    result[f"{key}_p{q}_us"] = round(1000 * quantile(ts, q / 100), 3)
            yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    a = p.parse_args()
    rows = [
        {"source": path.name, **r}
        for path in a.inputs
        for r in score(json.loads(path.read_text()))
    ]
    with a.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
