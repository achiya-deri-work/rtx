"""Regret against the deepest observed eligible search on each block."""

import math
from collections import Counter, defaultdict
from statistics import median


def summary(values):
    vals = sorted(values)
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "p50": median(vals),
        "p90": vals[math.ceil(0.9 * len(vals)) - 1],
        "p99": vals[math.ceil(0.99 * len(vals)) - 1],
        "worst": vals[-1],
    }


def prefix(rows, n):
    def valid(r):
        return (
            r["eligible"]
            and r["status"] == "ok"
            and not r.get("screen_only")
            and r["median_ms"] is not None
            and 0 < r["median_ms"] < math.inf
        )

    eligible = [r for r in rows if valid(r)]
    prior = [r for r in rows[:n] if valid(r)]
    if not prior or not eligible:
        return None
    best = min(eligible, key=lambda r: r["median_ms"])
    current = min(prior, key=lambda r: r["median_ms"])
    return {
        "regret": 100 * (current["median_ms"] / best["median_ms"] - 1),
        "winner_strategy": best["strategy"],
        "prefix": current["config_id"],
        "reference": best["config_id"],
    }


def report(sessions):
    # Progressive efforts can contain overlapping prefixes. Count a physical
    # case once, keeping comparisons inside one timing session.
    cases = {}
    for s in sessions:
        k = (
            s["model"],
            s["device"],
            s["family"],
            s["context"]["workload"].get("backward_state"),
        )
        if k not in cases or len(s["rows"]) > len(cases[k]["rows"]):
            cases[k] = s
    result = {}
    for n in (8, 16, 32):
        groups = defaultdict(list)
        gaps = defaultdict(Counter)
        excluded = Counter()
        for s in cases.values():
            family = s["family"]
            if len(s["rows"]) < n * 2:
                continue
            score = prefix(s["rows"], n)
            if score is None:
                excluded[family] += 1
                continue
            groups[family].append(score["regret"])
            if score["regret"] >= 3:
                gaps[family][score["winner_strategy"]] += 1
        result[str(n)] = {
            "by_family": {k: summary(v) for k, v in groups.items()},
            "pooled": summary([x for a in groups.values() for x in a]),
            "no_eligible": excluded,
            "gaps_above_3pct": gaps,
        }
    return result
