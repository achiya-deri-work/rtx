"""Rebuild and check all nine matched bidirectional E32 projection policies."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import report_projection_dy as audit
from .report_e32_masked import OPTS, SEEDS, write

ROOT = audit.e32.ROOT.parent / "selective_dy"
BASE = ("mx", "nv", "dy")
KEYS = (*BASE, "o", "qk", "qko", "qko_dx", "qko_dw", "qko_three")
SOURCES = (
    "train_e32_selective_dy",
    "e32_selective_dy",
    "situ_angle",
    "masked_e32_nearest",
    "compare_masked_updates",
    "experimental_direct_projection",
    "eden_dual_gradient",
)


def verify(d, opt, seed):
    path = audit.e32.ROOT / f"stack_{opt}{seed}.json"
    old = json.loads(path.read_bytes())
    audit.verify(old, "E32", opt, seed, None)
    assert d["meta"] == old["meta"] and d["extra"] == old["extra"]
    assert d["controls"] == audit.digest(path)
    assert d["plan"] == audit.digest(audit.e32.ROOT.parent / "jointdw1.json")
    assert set(d["source"]) == {s + ".py" for s in SOURCES}
    audit.verify_source(d["source"])
    assert d["reverse"] == old["reverse"]
    assert set(d["pairs"]) == {f"{a}_to_{b}" for a, b in combinations(KEYS, 2)}
    for name in ("counts", "history", "final", "setup"):
        assert set(d[name]) == set(KEYS)
    assert len(d["rows"]) == 16 * len(KEYS)
    audit.verify_measurements(d, "E32", seed, KEYS)
    assert not d["counts"]["mx"]
    for k in KEYS[1:]:
        assert d["counts"][k] == {
            "calls": {"qkv": 54, "o": 54},
            "round": old["counts"]["nv"]["seeded"],
        }
        assert d["history"][k][0][:2] == d["history"]["nv"][0][:2]
        assert d["final"][k]["rng"] == d["final"]["nv"]["rng"]
    assert len({d["history"][k][0][2] for k in KEYS[1:]}) == len(KEYS) - 1
    for k in BASE:
        assert d["history"][k] == old["history"][k] and d["final"][k] == old["final"][k]
    for ck, ref in zip(d["checks"], old["checks"], strict=True):
        assert set(ck["scores"]) == set(KEYS) and ck["step"] == ref["step"]
        assert all(ck["scores"][k] == ref["scores"][k] for k in BASE)


def compare(seeds, groups):
    pairs = [
        ("o", "qko"),
        ("qk", "qko"),
        ("qko", "dy"),
        ("qko", "qko_three"),
        ("qko_dx", "qko"),
        ("qko_dw", "qko"),
        ("qko_dw", "qko_dx"),
    ]
    for opt in OPTS:
        for a, b in pairs:
            trial = {(r["seed"], r["key"]): r for r in seeds if r["opt"] == opt}
            block = {
                (r["seed"], r["group"], r["key"]): r for r in groups if r["opt"] == opt
            }
            row = {"opt": opt, "base": a, "trial": b}
            for f in ("loss", "common", "late_delta", "acc_pp"):
                v = [trial[s, b][f] - trial[s, a][f] for s in SEEDS]
                row[f] = mean(v)
                row[f + "_sd"] = stdev(v)
                row[f + "_wins"] = sum((x > 0 if f == "acc_pp" else x < 0) for x in v)
            v = [
                block[s, i, a]["wall"] / block[s, i, b]["wall"]
                for s in SEEDS
                for i in range(4)
            ]
            row["speed"] = audit.ratio(v)
            row["faster"] = sum(x > 1 for x in v)
            yield row


def report(root=ROOT, corpus=None):
    seeds, groups, checks = [], [], []
    for opt in OPTS:
        for seed in SEEDS:
            d = json.loads((root / f"{opt}{seed}.json").read_bytes())
            verify(d, opt, seed)
            if corpus:
                audit.validate_corpus(corpus, d, "E32")
            trials, windows, curve = audit.measure(d, "E32", opt, seed, keys=KEYS)
            seeds.extend(trials)
            groups.extend(windows)
            checks.extend(curve)
    summary = list(audit.summary(seeds, groups, models=("E32",), keys=KEYS))
    for r in summary:
        block = [s for s in groups if r["key"] == s["key"] and s["opt"] == r["opt"]]
        for f in ("wall", "bwd", "wall_vs_mx", "wall_vs_nv"):
            r[f + "_p95"], r[f + "_p99"] = np.quantile(
                [s[f] for s in block], [0.95, 0.99]
            )
    return {
        "seeds": seeds,
        "groups": groups,
        "checks": checks,
        "summary": summary,
        "pairs": list(compare(seeds, groups)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    tables = report(args.root, args.corpus)
    for name, rows in tables.items():
        write(args.root / f"{name}.csv", rows)
