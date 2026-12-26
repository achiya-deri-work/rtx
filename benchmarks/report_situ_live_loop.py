"""Audit paired E128 wall times through validation and compare memory and scores."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

from . import compare_situ_live_loop as task
from .report_nvfp4_tail import write
from .report_situ_h128_learning import load, valid
from .score_nvfp4_goal import quantile

KEYS = ("mx", "nv")


def check_readout(record, reference):
    assert record["tracked"]["score"] == reference
    for name in ("tracked", "off"):
        part = record[name]
        assert valid(part["score"]) and 0 < part["ms"] < math.inf and part["extra"] > 0
    for n, delta, a, b in zip(
        record["mismatches"],
        record["max_delta"],
        reference,
        record["off"]["score"],
        strict=True,
    ):
        assert type(n) is int and 0 <= n <= 16 and 0 <= delta < math.inf
        assert (n == 0) == (delta == 0)
        if n == 0:
            assert a == b
        assert abs(a - b) <= n * delta / 16 + 2e-6


def check_sequence(doc, refs):
    orders = task.job.ORDERS
    if doc["opt"] == "muon":
        orders = [s.translate(str.maketrans("AB", "BA")) for s in orders]
    assert doc["orders"] == list(orders)
    cursor = dict.fromkeys(KEYS, 100)
    plan = [(g, "mx" if k == "A" else "nv") for g, s in enumerate(orders) for k in s]
    for row, (g, key) in zip(doc["rows"], plan, strict=True):
        cursor[key] += 100
        assert (row["group"], row["key"], row["step"]) == (g, key, cursor[key])
        assert (
            0 < row["gpu_ms"] < math.inf
            and 0 < row["train_ms"] < row["wall_ms"] < math.inf
        )
        assert row["wall_ms"] >= row["train_ms"] + row["tracked"]["ms"]
        check_readout(row, task.expected(refs[key], key, cursor[key]))
    assert cursor == dict.fromkeys(KEYS, 1700)


def audit(doc, opt):
    signature = task.signature
    assert (
        doc["opt"] == opt
        and doc["seed"] == 711
        and doc["gap"] == 4
        and doc["count"] == 100
    )
    assert doc["protocol"] == signature(task.ROOT / "protocol.md")
    assert doc["source"] == signature(Path(task.__file__))
    assert doc["live"] == signature(Path(task.live.__file__))
    assert all(doc["counts"][k] == 4 for k in task.live.study.inline.ROLES)
    assert doc["counts"]["bytes"] == task.live.study.inline.REMOVED
    refs = {}
    for k, path in task.paths(opt).items():
        assert doc["controls"][k] == signature(path)
        ref = refs[k] = load(path)
        assert all(
            doc[field] == ref[field]
            for field in ("device", "torch", "data", "validation", "opt")
        )
        assert doc["history"][k] == ref["history"][:1700]
        assert doc["warm"][k]["setup_s"] > 0
        check_readout(doc["warm"][k], task.expected(ref, k, 100))
    assert refs["nv"]["initial"] == refs["mx"]["init"]
    check_sequence(doc, refs)


def by_clock(doc, clock):
    rows = doc["rows"]

    def sample(key, g=None):
        return [
            r[clock] for r in rows if r["key"] == key and (g is None or r["group"] == g)
        ]

    mx, nv = map(sample, KEYS)
    groups = [median(sample("mx", g)) / median(sample("nv", g)) for g in range(4)]
    out = {
        "opt": doc["opt"],
        "clock": clock,
        "paired": median(groups),
        "pooled": median(mx) / median(nv),
        "total_ratio": sum(mx) / sum(nv),
        "groups_passing": sum(x >= 1.30 for x in groups),
        **{f"group{i + 1}": v for i, v in enumerate(groups)},
    }
    for name, values in zip(KEYS, (mx, nv), strict=True):
        out[name + "_targets_s"] = 32768 * 100 * 1000 / mean(values)
        out[name + "_mean_ms"] = mean(values)
        for p in (50, 95, 99):
            out[f"{name}_p{p}_ms"] = quantile(values, p / 100)
    return out


def quality(doc, key):
    rows = [r for r in doc["rows"] if r["key"] == key]
    obs = [doc["warm"][key], *rows]
    out = {"opt": doc["opt"], "training": key, "batch_count": 16 * len(obs)}
    for j, k in enumerate(("loss", "accuracy")):
        out[k + "_mismatches"] = sum(r["mismatches"][j] for r in obs)
        out[k + "_max_delta"] = max(r["max_delta"][j] for r in obs)
        out[k + "_changed_means"] = sum(
            r["tracked"]["score"][j] != r["off"]["score"][j] for r in obs
        )
    for k in ("tracked", "off"):
        vals = [r[k]["ms"] for r in rows]
        out[k + "_mib"] = max(r[k]["extra"] for r in rows) / 2**20
        out[k + "_mean_ms"] = mean(vals)
        for p in (50, 95, 99):
            out[f"{k}_p{p}_ms"] = quantile(vals, p / 100)
    out["off_speed"] = out["tracked_mean_ms"] / out["off_mean_ms"]
    out["host_us_per_step"] = mean(
        (r["wall_ms"] - r["gpu_ms"] - r["tracked"]["ms"]) * 10 for r in rows
    )
    return out


def estimate(doc, interval):
    """Change only the amortized cost of scoring, preserving host work and logging."""
    assert interval >= task.COUNT
    projected = [
        {
            **r,
            "estimated_ms": r["wall_ms"]
            - r["tracked"]["ms"] * (1 - task.COUNT / interval),
        }
        for r in doc["rows"]
    ]
    return {
        "updates_between_validations": interval,
        **by_clock({**doc, "rows": projected}, "estimated_ms"),
    }


def report(folder):
    times, checks, estimates = [], [], []
    for opt in ("muon", "adamw"):
        doc = load(folder / f"{opt}.json")
        audit(doc, opt)
        times.extend(by_clock(doc, k) for k in ("gpu_ms", "train_ms", "wall_ms"))
        checks.extend(quality(doc, k) for k in KEYS)
        estimates.extend(estimate(doc, n) for n in (100, 200, 300, 500))
    write(folder / "timing.csv", times)
    write(folder / "validation.csv", checks)
    write(folder / "estimates.csv", estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=task.ROOT)
    report(parser.parse_args().out)
