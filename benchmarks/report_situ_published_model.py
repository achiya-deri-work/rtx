"""Audit the H128 decoder runs and regenerate timing distributions."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .score_nvfp4_goal import quantile


def audit(d, *, depth=4):
    control = d["control"]
    keys = {control, "publish"}
    assert d["depth"] == depth and d["seed"] == 711 and d["steps"] == 524
    assert len(d["groups"]) == 4 and set(d["history"]) == keys
    assert [c["step"] for c in d["checks"]] == [12, 140, 268, 396, 524]
    for key in keys:
        history = d["history"][key]
        assert len(history) == 524
        assert all(
            0 <= acc <= 1 and loss > 0 and norm > 0 and math.isfinite(loss + norm)
            for loss, acc, norm in history
        )
        for g in d["groups"]:
            assert (
                set(g) == keys
                and len(g[key]) == 4
                and all(t > 0 and math.isfinite(t) for t in g[key])
            )
        for c in d["checks"]:
            loss, acc = c["validation"][key]
            assert 0 <= acc <= 1 and 0 < loss < math.inf
    ratios = [median(g[control]) / median(g["publish"]) for g in d["groups"]]
    assert ratios == d["ratios"] and d["gain"] == 1 / median(1 / x for x in ratios)
    if control in ("rescan", "original"):
        assert d["history"][control] == d["history"]["publish"]
        assert all(
            c["validation"][control] == c["validation"]["publish"] for c in d["checks"]
        )
    else:
        for k in keys:
            rows = d["phase_ms"][k]
            assert len(rows) == 16
            assert all(
                len(row) == 3 and all(0 < x < math.inf for x in row) for row in rows
            )


def rows(root):
    for e, gpu in [(64, 1), (128, 0)]:
        for opt in ("adamw", "muon"):
            prior = None
            studies = [("rescan", ""), ("mx", "")]
            if (e, opt) in ((64, "adamw"), (128, "muon")):
                studies.extend([("mx", "wide"), ("original", "")])
            for ctrl, suffix in studies:
                path = root / f"pum{e}{opt}{ctrl}{gpu}{suffix}.json"
                d = json.loads(path.read_text())
                assert (d["experts"], d["opt"], d["control"], d["reverse"]) == (
                    e,
                    opt,
                    ctrl,
                    bool(gpu),
                )
                assert d["tokens"] == (4096 if e == 64 else 8192)
                audit(d)
                if prior:
                    if suffix:
                        assert d["matched_wide"] == f"pum{e}{opt}mx{gpu}.json"
                        assert d["history"] == prior["history"]
                        assert d["checks"] == prior["checks"]
                    for key in (
                        "data",
                        "validation",
                        "init",
                        "params",
                        "device",
                        "torch",
                    ):
                        assert d[key] == prior[key]
                    assert prior["history"]["publish"] == d["history"]["publish"]
                    assert all(
                        a["validation"]["publish"] == b["validation"]["publish"]
                        for a, b in zip(prior["checks"], d["checks"], strict=True)
                    )
                prior = d
                for key in (ctrl, "publish"):
                    times = [t for g in d["groups"] for t in g[key]]
                    phase = (
                        [median(v) for v in zip(*d["phase_ms"][key], strict=True)]
                        if ctrl == "mx"
                        else [""] * 3
                    )
                    loss, acc = d["checks"][-1]["validation"][key]
                    yield {
                        "file": path.name,
                        "arm": key,
                        "experts": e,
                        "optimizer": opt,
                        "tokens": d["tokens"],
                        "parameters": d["params"],
                        "median_ms": median(times),
                        "p95_ms": quantile(times, 0.95),
                        "p99_ms": quantile(times, 0.99),
                        "tokens_s": round(d["tokens"] * 1000 / median(times)),
                        "publish_gain": d["gain"],
                        "min_group": min(d["ratios"]),
                        "max_group": max(d["ratios"]),
                        "resident_mib": d["resident_bytes"][key] / 2**20,
                        "fwd_ms": phase[0],
                        "backward_ms": phase[1],
                        "clip_optimizer_ms": phase[2],
                        "val_loss": loss,
                        "val_accuracy": acc,
                    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        nargs="?",
        default=Path("docs/nvfp4_goal/published_grid/model"),
    )
    root = parser.parse_args().root
    data = list(rows(root))
    with (root / "timings.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
