"""Compare global price count and learned bias at identical E32 precision boundaries."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import write


def report(folder, stem):
    rows = []
    for board in [0, 1]:
        d = json.loads((folder / f"{stem}{board}.json").read_bytes())
        old = json.loads(
            (
                folder.parents[2] / "masked_e32" / "stack" / "axes" / f"eax{board}.json"
            ).read_bytes()
        )
        assert d["meta"] == old["meta"] and d["archive"] == old["archive"]
        assert d["device"] == d["meta"]["device"] and d["torch"] == d["meta"]["torch"]
        labels = list(d["variants"])
        assert d["reverse"] == bool(board)
        assert [(r["group"], r["key"]) for r in d["rows"]] == [
            (g, k) for g in range(4) for k in order(labels, g, d["reverse"])
        ]
        for fmt, arch in [("mx", "mx_side_v4_count"), ("nv", "nv_side_rotary_count")]:
            base = fmt + "_base_side_count"
            assert d["history"][base] == old["history"][arch]
            for x, y in zip(d["checks"], old["checks"], strict=True):
                assert x["step"] == y["step"] and x["scores"][base] == y["scores"][arch]
        for k in labels:
            fmt, rest = k.split("_", 1)
            mx = "mx_" + rest
            base = fmt + "_base_side_count"
            assert d["sites"][k] == [6 if fmt == "nv" else 0, 6]
            assert len(d["calls"][k]) == 6 and min(d["calls"][k]) >= 6
            assert len(d["history"][k]) == 524 and all(
                isfinite(v) for row in d["history"][k] for v in row
            )
            assert d["variants"][k] == d["variants"][base]
            if k != base:
                assert d["history"][k] != d["history"][base]
            if fmt == "nv":
                assert d["plans"][k] == d["plans"][base]
            samples = [r for r in d["rows"] if r["key"] == k]
            assert [r["step"] for r in samples] == list(range(44, 525, 32))
            loss, acc = d["checks"][-1]["scores"][k]
            assert isfinite(loss) and 0 <= acc <= 1
            p = paired(d["rows"], base, k)
            rows.append(
                {
                    "optimizer": d["meta"]["opt"],
                    "key": k,
                    "loss": loss,
                    "error_pct": 100 * (1 - acc),
                    "vs_original": p["speed"],
                    "wins": sum(g > 1 for g in p["groups"]),
                    "vs_matched_mx": paired(d["rows"], mx, k)["speed"],
                    **distribution([r["wall_ms"] for r in samples], "ms"),
                    **{
                        name: median(r["phase_ms"][j] for r in samples)
                        for j, name in enumerate(("forward", "backward", "update"))
                    },
                }
            )
    write(folder / f"{stem}_summary.csv", rows)
    for r in rows:
        print(
            r["optimizer"],
            r["key"],
            *(
                round(r[k], 5)
                for k in (
                    "loss",
                    "error_pct",
                    "vs_original",
                    "wins",
                    "vs_matched_mx",
                    "ms_p50",
                )
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--stem", default="b32")
    a = p.parse_args()
    report(a.folder, a.stem)
