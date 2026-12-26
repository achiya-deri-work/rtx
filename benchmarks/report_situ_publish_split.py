"""Generate the H128 published-peak scorecard from unaggregated timing groups."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

from .score_nvfp4_goal import quantile

ROOT = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/published"


def rows(root):
    for name in ("pair0", "pair1", "cold0", "cold1"):
        for row in json.loads((root / f"{name}.json").read_text())["rows"]:
            e, c, k, d, h = row["shape"]
            for key in ("nv", "mx"):
                if key + "_pair" not in row:
                    continue
                pair = row[key + "_pair"]
                for j, phase in enumerate(
                    ("forward", "backward", "optimizer", "update", "forward_backward")
                ):

                    def samples(group, arm, j=j):
                        return [
                            (x[j] if j < 4 else x[0] + x[1]) * 1000 for x in group[arm]
                        ]

                    candidate = [samples(g, "publish") for g in pair["groups"]]
                    control = [samples(g, key) for g in pair["groups"]]
                    ratios = [
                        median(a) / median(b)
                        for a, b in zip(control, candidate, strict=True)
                    ]
                    a = [x for batch in control for x in batch]
                    b = [x for batch in candidate for x in batch]
                    yield {
                        "source": name + ".json",
                        "experts": e,
                        "width": d,
                        "hidden": h,
                        "k": k,
                        "tokens": e * c // k,
                        "optimizer": row["optimizer"],
                        "reverse": row["selected"]["reverse"],
                        "early_quarters": row["selected"]["early_quarters"],
                        "traffic_bytes": row["traffic_bytes"],
                        "control": "serial" if key == "nv" else "mxfp8",
                        "phase": phase,
                        "observations": len(b),
                        "calls": row["repeats"] * len(b),
                        "paired": round(1 / median(1 / r for r in ratios), 6),
                        "pooled": round(median(a) / median(b), 6),
                        "weakest": round(min(ratios), 6),
                        "group_wins": sum(r > 1 for r in ratios),
                        "summary_bytes": row["summary_bytes"],
                        "control_capture": row["capture_bytes"][key],
                        "selected_capture": row["capture_bytes"]["publish"],
                        **{
                            f"{tag}_p{q}_us": round(quantile(vals, q / 100), 4)
                            for tag, vals in (("control", a), ("selected", b))
                            for q in (50, 95, 99)
                        },
                    }


if __name__ == "__main__":
    data = list(rows(ROOT))
    out = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(data)
