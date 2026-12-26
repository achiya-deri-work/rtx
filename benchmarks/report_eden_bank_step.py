"""Audit paired full-step timings, including group medians and phase traces."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .profile_eden_bank_step import (
    CASES,
    OPTIMIZERS,
    ORDERS,
    PHASES,
    SIZE,
    SOURCE,
    plans,
    sequence,
    summary,
)
from .report_eden_matrix import write


def analyze(raw, base, opt):
    control = json.loads(
        (base / "e36" / opt / "constant" / "fixed-711.json").read_text()
    )
    if (
        raw["source"] != SOURCE
        or raw["optimizer"] != opt
        or raw["seed"] != 711
        or raw["input_hash"] != control["tokens_hash"]
        or raw["torch"] != control["torch"]
        or raw["device"] != control["device"]
        or not raw["deterministic"]
        or raw["updates_per_sample"] != SIZE
        or {int(k): v for k, v in raw["options"].items()} != plans(base)
    ):
        raise ValueError("Mismatched timing recipe")
    checks = raw["master_matches"]
    if (
        set(map(int, checks)) != {1, 8, 40, 72, 104, 136, 148}
        or len(set(checks.values())) != 7
    ):
        raise ValueError("Missing update checks")
    times = {k: [] for k in CASES}
    for i, (order, group) in enumerate(zip(ORDERS, raw["samples"], strict=True)):
        current = {k: [] for k in CASES}
        for k, r in zip(sequence(order, i), group, strict=True):
            if (
                r["arm"] != k
                or not 0 < r["ms"] < math.inf
                or r["end"] != 8 + SIZE * (4 * i + len(current[k]) + 1)
            ):
                raise ValueError("Invalid timing or ordering")
            current[k].append(r)
        for a, b in zip(current["original"], current["tuned"], strict=True):
            if a["last"] != b["last"]:
                raise ValueError("Different losses or gradient norms")
        for k in CASES:
            times[k].append([v["ms"] for v in current[k]])
    for k in CASES:
        elapsed = summary([v for group in times[k] for v in group])
        if raw["ms"][k] != elapsed:
            raise ValueError("Bad quantiles")
        traces = raw["phase_ms"][k]
        if len(traces) != 12 or any(
            set(r) != set(PHASES) or not all(0 < x < math.inf for x in r.values())
            for r in traces
        ):
            raise ValueError("Incomplete trace")
        ratios = [
            median(ref) / median(cand)
            for ref, cand in zip(times[k], times["tuned"], strict=True)
        ]
        yield {
            "optimizer": opt,
            "case": k,
            **elapsed,
            "ktps": 7680 / elapsed["p50"],
            "tuned_speedup": 1 / median(1 / r for r in ratios),
            "worst": min(ratios),
            "best": max(ratios),
            "wins": sum(r > 1 for r in ratios),
            **{p + "_ms": median(r[p] for r in traces) for p in PHASES},
        }


def report(root):
    rows = []
    for opt in OPTIMIZERS:
        data = json.loads((root / f"{opt}_step.json").read_text())
        rows.extend(analyze(data, root.parent, opt))
    write(root, "step", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
