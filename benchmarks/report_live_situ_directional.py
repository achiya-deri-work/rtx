"""Validate all directional E128 fused replays and summarize paired clocks."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

from benchmarks.archive_sources import same_sources

from . import live_situ_directional as task
from .report_nvfp4_tail import write
from .report_situ_h128_learning import load, valid
from .score_nvfp4_goal import quantile


def audit_sequence(doc, refs):
    keys = list(refs)
    orders = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]
    if doc["opt"] == "muon":
        orders = [s.translate(str.maketrans("AB", "BA")) for s in orders]
    assert doc["orders"] == orders and (doc["gap"], doc["count"]) == (4, 100)
    readings = {k: [doc["warm"][k]["native"]] for k in keys}
    plan = [
        (g, keys[letter == "B"]) for g, order in enumerate(orders) for letter in order
    ]
    for row, (g, key) in zip(doc["rows"], plan, strict=True):
        readings[key].append(row["native"])
        assert (row["group"], row["key"], row["step"]) == (
            g,
            key,
            100 * len(readings[key]),
        )
        assert 0 < row["gpu_ms"] < math.inf
        assert 0 < row["train_ms"] < row["wall_ms"] < math.inf
        assert 0 < row["tracked"]["ms"] <= row["wall_ms"] - row["train_ms"]
        assert valid(row["tracked"]["score"])
        if key == "mx":
            assert row["tracked"]["score"] == row["native"]
    for key, ref in refs.items():
        assert len(readings[key]) == 17 and len(doc["tail"][key]) == 13
        assert readings[key] + doc["tail"][key] == [p["native"] for p in ref["fixed"]]
        assert len(doc["history"][key]) == 3000
        assert doc["history"][key] == ref["history"][:3000]


def audit(doc, opt, seed):
    assert (doc["opt"], doc["seed"]) == (opt, seed)
    assert same_sources(
        doc["sources"],
        task.fingerprints(),
        "c8f053f5270d6a6e5fad8c412c19379682d2564e1f6994b43d8b70d871200425",
    )
    sources = task.paths(opt, seed)
    refs = {k: load(p) for k, p in sources.items()}
    assert doc["controls"] == {k: task.pair.signature(p) for k, p in sources.items()}
    for ref in refs.values():
        assert all(
            ref[k] == doc[k]
            for k in ("device", "torch", "data", "validation", "seed", "opt")
        )
        assert ref["init"] == refs["directional"]["init"]
    banks = doc["banks"]
    assert banks["gate"] == banks["down"] >= 4
    counts = doc["counts"]
    copies, rem = divmod(counts["qkv"], 4)
    assert not rem and 1 <= copies <= (1 if "mx" in sources else 2)
    for k in (*task.train.inline.ROLES, "shared_dx", "shared_output"):
        assert counts[k] == 4 * copies
    assert counts["bytes"] == task.train.inline.REMOVED * copies
    if "mx" in sources:
        assert counts["mx_dx"] == 4 and counts["mx_output"] >= 4
    audit_sequence(doc, refs)


def by_clock(doc, clock):
    control = next(iter(task.paths(doc["opt"], doc["seed"])))
    keys = (control, "directional")

    def samples(key, g=None):
        return [
            r[clock] / 100
            for r in doc["rows"]
            if r["key"] == key and (g is None or r["group"] == g)
        ]

    ratios = [
        median(samples(control, g)) / median(samples("directional", g))
        for g in range(4)
    ]
    threshold = 1.30 if control == "mx" else 1.0
    result = {
        "opt": doc["opt"],
        "seed": doc["seed"],
        "control": control,
        "clock": clock,
        "paired": median(ratios),
        "threshold": threshold,
        "passing": sum(v >= threshold for v in ratios),
        **{f"group{g + 1}": v for g, v in enumerate(ratios)},
    }
    for role, k in zip(("baseline", "directional"), keys, strict=True):
        vals = samples(k)
        assert len(vals) == 16
        result[role + "_targets_s"] = 32768000 / mean(vals)
        for p in (50, 95, 99):
            result[f"{role}_p{p}_ms"] = quantile(vals, p / 100)
    return result


def report(folder):
    rows = []
    for seed in task.control.SEEDS:
        for opt in ("adamw", "muon"):
            doc = load(folder / f"{opt}{seed}.json")
            audit(doc, opt, seed)
            for clock in ("gpu_ms", "train_ms", "wall_ms"):
                r = by_clock(doc, clock)
                print(opt, seed, clock, round(r["paired"], 5), r["passing"])
                rows.append(r)
    write(folder / "timing.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=task.ROOT)
    report(p.parse_args().folder)
