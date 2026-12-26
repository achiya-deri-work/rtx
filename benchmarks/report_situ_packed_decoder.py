"""Verify matched training and timing of the packed E128 trainer."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

from . import compare_situ_packed_decoder as task
from .report_nvfp4_tail import write
from .report_situ_h128_learning import load
from .score_nvfp4_goal import quantile


def audit_series(d, refs):
    orders = list(task.job.ORDERS)
    reverse = d["opt"] == "muon"
    if reverse:
        orders = [s.translate(str.maketrans("AB", "BA")) for s in orders]
    assert d["orders"] == orders and len(d["rows"]) == 48
    observed = {k: [d["setup"][k]["native"]] for k in refs}
    for g, s in enumerate(orders):
        rows = d["rows"][12 * g : 12 * (g + 1)]
        for base in ("mx", "fresh"):
            assert (
                "".join(
                    "A" if r["key"] == base else "B"
                    for r in rows
                    if r["key"] in (base, "delayed")
                )
                == s
            )
        for r, k in zip(rows, task.sequence(g, s, reverse), strict=True):
            observed[k].append(r["native"])
            assert (r["group"], r["key"], r["step"]) == (g, k, 100 * len(observed[k]))
            assert all(0 < r[c] < math.inf for c in ("wall_ms", "gpu_ms"))
    assert len(d["tail"]) == 13
    observed["delayed"].extend(d["tail"])
    for k, ref in refs.items():
        n = 30 if k == "delayed" else 17
        assert observed[k] == [p["native"] for p in ref["fixed"][:n]]
        assert len(d["history"][k]) == 100 * n
        assert d["history"][k] == ref["history"][: 100 * n]


def audit(d, opt, seed):
    assert d["opt"] == opt and d["seed"] == seed
    files = task.paths(opt, seed)
    assert d["sources"] == task.signatures()
    assert d["controls"] == {k: task.old.pair.signature(f) for k, f in files.items()}
    refs = {k: load(f) for k, f in files.items()}
    for r in refs.values():
        assert all(
            d[k] == r[k]
            for k in ("device", "torch", "data", "validation", "seed", "opt")
        )
        assert r["init"] == refs["mx"]["init"]
    for key in ("fresh", "delayed"):
        counts = d["counts"][key]
        for name in (*task.old.train.inline.ROLES, "shared_dx", "shared_output"):
            assert counts[name] == 4
        assert counts["bytes"] == task.old.train.inline.REMOVED
    counts = d["counts"]["mx"]
    assert counts["mx_dx"] == 4 and counts["mx_output"] >= 4
    audit_series(d, refs)


def timing(doc, clock, base):
    def sample(key, g=None):
        return [
            r[clock]
            for r in doc["rows"]
            if r["key"] == key and (g is None or r["group"] == g)
        ]

    ratios = [median(sample(base, g)) / median(sample("delayed", g)) for g in range(4)]
    row = {
        "opt": doc["opt"],
        "seed": doc["seed"],
        "control": base,
        "clock": clock,
        "paired": median(ratios),
        **{f"group{i + 1}": r for i, r in enumerate(ratios)},
    }
    for k, label in [(base, "control"), ("delayed", "delayed")]:
        samples = sample(k)
        assert len(samples) == 16
        row[f"{label}_targets_s"] = 32768000 / mean(samples)
        for p in (50, 95, 99):
            row[f"{label}_p{p}_ms"] = quantile(samples, p / 100)
    return row


def report(folder):
    rows = []
    for opt in ("adamw", "muon"):
        d = load(folder / f"{opt}711.json")
        audit(d, opt, 711)
        for clock in ("gpu_ms", "wall_ms"):
            for key in ("mx", "fresh"):
                row = timing(d, clock, key)
                print(opt, clock, key, round(row["paired"], 5))
                rows.append(row)
    write(folder / "timing.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=task.ROOT)
    report(p.parse_args().folder)
