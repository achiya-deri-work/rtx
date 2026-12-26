"""Audit paired SiTU register gate samples and emit complete layer percentiles."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .score_nvfp4_goal import quantile


def records(root):
    for path in sorted(root.glob("*.json")):
        for case in json.loads(path.read_text()):
            if "pairs" not in case:
                continue
            e, c, k, d, h = case["shape"]
            for label, pair in case["pairs"].items():
                training = "ratios" in pair
                groups = pair["groups"]
                assert len(groups) == 4
                for i, phase in enumerate(
                    ("forward", "backward", "joint") if training else ("inference",)
                ):
                    ratios = []
                    xs, ys = [], []
                    for group in groups:
                        if training:
                            a, b = (
                                [s[i + 1] for s in group if s[0] == arm]
                                for arm in (label, "register")
                            )
                        else:
                            a, b = group["A"], group["B"]
                        assert len(a) == len(b) == 4
                        xs.extend(a)
                        ys.extend(b)
                        ratios.append(median(a) / median(b))
                    gain = 1 / median(1 / t for t in ratios)
                    assert (
                        abs(
                            gain - (pair["speedup"][i] if training else pair["speedup"])
                        )
                        < 1e-6
                    )
                    row = {
                        "study": path.stem,
                        "tokens": e * c // k,
                        "experts": e,
                        "top_k": k,
                        "D": d,
                        "H": h,
                        "phase": phase,
                        "comparison": label,
                        "logical": case.get("logical", False),
                        "samples_per_arm": len(xs),
                        "speedup": round(gain, 5),
                        "groups_faster": sum(x > 1 for x in ratios),
                        "groups_at_target": sum(x >= 1.35 for x in ratios)
                        if label == "mx" and phase != "joint"
                        else "",
                        "min_group": round(min(ratios), 5),
                        "max_group": round(max(ratios), 5),
                    }
                    for arm, data in (("control", xs), ("register", ys)):
                        for p in (50, 95, 99):
                            row[f"{arm}_p{p}_us"] = round(
                                quantile(data, p / 100) * 1000, 3
                            )
                    yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=Path("docs/nvfp4_goal/gate_exchange")
    )
    root = parser.parse_args().folder
    rows = list(records(root))
    with (root / "layers.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
