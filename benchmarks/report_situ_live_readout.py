"""Audit live MXFP8 evaluation against transferred weights and time both readouts."""

import argparse
import math
from pathlib import Path
from statistics import mean

from . import report_situ_h128_learning as metric
from . import situ_live_readout as trial
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

signature = trial.control.signature


def audit(d, opt, folder):
    path = folder / opt / "finish711.json"
    ref = metric.load(path)
    old = trial.study.inline.ROOT / opt / "inline711.json"
    nv = metric.load(old)
    assert d["opt"] == opt == ref["opt"] and ref["seed"] == 711
    assert d["parent"] == signature(path) and ref["inline"] == signature(old)
    assert d["source"] == signature(Path(trial.__file__))
    assert d["protocol"] == signature(trial.ROOT / "protocol.md")
    assert d["history"] == nv["history"][:3000] and d["initial"] == nv["init"]
    for key in ("data", "validation", "device", "torch"):
        assert d[key] == ref[key] == nv[key]
    assert d["warm"]["nv"]["values"] == nv["fixed"][0]["native"]
    assert metric.valid(d["warm"]["mx"]["values"])
    assert d["peak_bytes"] > 0 and d["additional_bytes"] >= 0
    assert d["setup_s"] > 0 and d["view_s"] > 0
    for row, prior in zip(d["rows"], nv["fixed"][1:], strict=True):
        assert row["step"] == prior["step"] and row["nv"] == prior["native"]
        assert metric.valid(row["mx"])
        assert row["first"] == (
            "nv" if (row["step"] // 100) % 2 == int(opt == "muon") else "mx"
        )
        for key in ("gpu_ms", "train_ms", "mx_ms", "nv_ms"):
            assert 0 < row[key] < math.inf
    for row, branch in zip(d["rows"][-5:], ref["rows"][:5], strict=True):
        assert branch["basis"] == "data" and row["step"] == branch["refstep"]
        assert row["mx"] == branch["readout"]
    assert len(d["rows"]) == 29


def timing(doc):
    rows = doc["rows"]
    total = doc["loop_ms"]
    count = len(rows)
    sums = {
        k: sum(r[k] for r in rows) for k in ("train_ms", "gpu_ms", "nv_ms", "mx_ms")
    }
    other = total - sums["train_ms"] - sums["mx_ms"] - sums["nv_ms"]
    assert 0 <= other < total and math.isfinite(total)
    out = {
        "opt": doc["opt"],
        "updates": count * 100,
        "setup_s": doc["setup_s"],
        "view_ms": 1000 * doc["view_s"],
        "additional_bytes": doc["additional_bytes"],
        "peak_mib": doc["peak_bytes"] / 2**20,
        "gpu_step_ms": sums["gpu_ms"] / (100 * count),
        "train_step_ms": sums["train_ms"] / (100 * count),
        "loop_s": total / 1000,
        "printing_and_loop_ms": other,
        "host_us_per_step": (sums["train_ms"] - sums["gpu_ms"] + other) * 10 / count,
    }
    for name in ("nv", "mx"):
        out[name + "_first_s"] = doc["warm"][name]["seconds"]
        values = [r[name + "_ms"] for r in rows]
        for p in (50, 95, 99):
            out[f"{name}_p{p}_ms"] = quantile(values, p / 100)
        out[name + "_mean_ms"] = mean(values)
    for name, ms in (
        ("train", sums["train_ms"]),
        ("nv", sums["train_ms"] + sums["nv_ms"]),
        ("mx", sums["train_ms"] + sums["mx_ms"]),
        ("both", total),
    ):
        out[name + "_targets_s"] = count * 100 * 32768 * 1000 / ms
    out["extra_pct"] = 100 * (out["nv_targets_s"] / out["mx_targets_s"] - 1)
    return out


def report(folder):
    stats = []
    results = []
    for opt in ("muon", "adamw"):
        doc = metric.load(folder / "live" / f"{opt}.json")
        audit(doc, opt, folder)
        stats.append(timing(doc))
        for row in doc["rows"]:
            results.append(
                {
                    "opt": opt,
                    **{k: v for k, v in row.items() if k not in ("nv", "mx")},
                    "nv_loss": row["nv"][0],
                    "mx_loss": row["mx"][0],
                    "nv_accuracy": 100 * row["nv"][1],
                    "mx_accuracy": 100 * row["mx"][1],
                    "loss_change": row["mx"][0] - row["nv"][0],
                    "accuracy_change_pp": 100 * (row["mx"][1] - row["nv"][1]),
                }
            )
    write(folder / "live" / "timing.csv", stats)
    write(folder / "live" / "intervals.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=trial.study.ROOT)
    report(parser.parse_args().out)
