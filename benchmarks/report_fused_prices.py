"""Audit the library QB timings and separate host work from held-out evaluation."""

import argparse
from pathlib import Path
from statistics import mean, median

from . import report_situ_live_loop as live
from .probe_fused_prices import CASES, ORDERS, REPLAYS


def breakdown(doc, key):
    rows = [r for r in doc["rows"] if r["key"] == key]
    # Times in ms per 100 updates. The last term includes printing and timer overhead.
    parts = {
        "readback": [(r["train_ms"] - r["gpu_ms"]) * 10 for r in rows],
        "validation": [r["tracked"]["ms"] * 10 for r in rows],
        "logging_other": [
            (r["wall_ms"] - r["train_ms"] - r["tracked"]["ms"]) * 10 for r in rows
        ],
        "total": [(r["wall_ms"] - r["gpu_ms"]) * 10 for r in rows],
    }
    out = {"opt": doc["opt"], "key": key}
    for part, values in parts.items():
        out[part + "_mean_us"] = mean(values)
        for p in (50, 95, 99):
            out[f"{part}_p{p}_us"] = live.quantile(values, p / 100)
    out["validation_share"] = sum(parts["validation"]) / sum(parts["total"])
    return out


def report(folder):
    timings, overhead, prices = [], [], []
    for i, opt in enumerate(("adamw", "muon")):
        doc = live.load(folder / f"liblive{i}.json")
        live.audit(doc, opt)
        assert doc["qb_backend"] == "native_warp_fused" and doc["qb_threads"] == 256
        assert all(live.task.signature(Path(p)) == v for p, v in doc["library"].items())
        timings.extend(live.by_clock(doc, k) for k in ("gpu_ms", "train_ms", "wall_ms"))
        overhead.extend(breakdown(doc, k) for k in live.KEYS)
        probe = live.load(folder / f"libprobe{i}.json")
        assert probe["device"] == doc["device"] and probe["torch"] == doc["torch"]
        assert probe["replays"] == REPLAYS and len(probe["rows"]) == len(CASES) * 4
        assert probe["orders"] == [
            s.translate(str.maketrans("AB", "BA")) if i else s for s in ORDERS
        ]
        for n, e, k in CASES:
            rows = [r for r in probe["rows"] if (r["n"], r["e"], r["k"]) == (n, e, k)]
            assert [r["group"] for r in rows] == list(range(4))
            out = {"gpu": i, "tokens": n, "experts": e, "k": k, "wide": rows[0]["wide"]}
            for key in ("A", "B"):
                values = [v for r in rows for v in r["us"][key]]
                assert len(values) == 16 and all(0 < v < float("inf") for v in values)
                for p in (50, 95, 99):
                    out[f"{key}_p{p}_us"] = live.quantile(values, p / 100)
            ratios = [median(r["us"]["A"]) / median(r["us"]["B"]) for r in rows]
            assert ratios == [r["speed"] for r in rows]
            out.update(
                paired=median(ratios),
                minimum=min(ratios),
                wins=sum(v > 1 for v in ratios),
            )
            prices.append(out)
    for name, rows in (("timing", timings), ("overhead", overhead), ("prices", prices)):
        live.write(folder / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=Path("docs/nvfp4_goal/price_layout/library"),
    )
    report(p.parse_args().folder)
