"""Recheck the archived matched E32 gradient-source experiment."""

import argparse
import math
from pathlib import Path
from statistics import mean, median, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_bound_directions as cross
from . import train_situ_dw_source as study
from .report_nvfp4_tail import write
from .score_nvfp4_goal import quantile

ROOT, load = study.ROOT, study.load
PATHS = ("original", "direct", "mx")


def timings(data, tokens):
    assert data["plan"] == "grouped_direct_max"
    assert len(data["draws"]) == 3 and len(data["groups"]) == 4
    for draw in data["draws"]:
        assert set(draw) == set(PATHS)
        for v in draw.values():
            assert len(v) == 5 and all(0 < e < 0.6 for e in v)
        assert [
            a == b for a, b in zip(draw["original"], draw["direct"], strict=True)
        ] == [True, True, False, True, True]
    for block in data["groups"]:
        assert set(block) == set(PATHS)
        for samples in block.values():
            assert len(samples) == 4
            for row in samples:
                assert len(row) == 4 and all(0 < v < 10 for v in row)
                assert math.isclose(sum(row[:3]), row[3], abs_tol=1e-5)
    for i, phase in enumerate(("forward", "backward", "optimizer", "update")):
        medians = [
            {k: median(y[i] for y in g[k]) for k in PATHS} for g in data["groups"]
        ]
        for k in PATHS:
            values = [1000 * y[i] for g in data["groups"] for y in g[k]]
            mx = [m["mx"] / m[k] for m in medians]
            original = [m["original"] / m[k] for m in medians]
            yield {
                "tokens": tokens,
                "phase": phase,
                "path": k,
                "n": len(values),
                "us": median(values),
                "p95": quantile(values, 0.95),
                "p99": quantile(values, 0.99),
                "mx_ratio": median(mx),
                "min_mx": min(mx),
                "vs_prior": median(original),
                "wins": sum(y > 1 for y in original),
                "bytes": data["bytes"][k],
            }


def setup(tokens, meta, prior, control):
    assert meta["tokens"] == prior["tokens"] == tokens
    assert same_sources(
        meta["sources"],
        study.sources(5 if tokens == 4096 else 0),
        "2d1a2b171468f47d9e771091238b3f7fb1c2328cf3c88a36e53b4098bb7cf1e7",
        "3366941b07cbab67a84a86a0e99515ff90e371300ab3cd9ea89b70d531022776",
    )
    assert meta["plans"] == [r["winner"] for r in prior["setup"]]
    for field in ("device", "torch"):
        assert meta[field] == prior[field]
    assert meta["control"] == dict(
        control, history=control["history"][:100], records=control["records"][:1]
    )


def scores(trial, ref, tokens, seed, verify_data):
    cross.audit.audit(ref, tokens, seed, verify_data)
    arm = trial["direct"]
    original = ref["selected"]
    assert trial["hashes"] == ref["hashes"] and trial["seed"] == seed
    cross.check_history(arm)
    for field in ("init", "parameters"):
        assert arm[field] == original[field]
    # Changing dGate/dUp cannot affect any dX, dRoute or non-expert
    # gradient on the first step, even in preceding blocks.
    assert arm["history"][0][:3] == original["history"][0][:3]
    # One FP32 norm can coincide even when its underlying tensors differ.
    assert any(
        a != b
        for a, b in zip(arm["history"][0][3:], original["history"][0][3:], strict=True)
    )
    for a, b in zip(arm["records"], original["records"], strict=True):
        assert a["rng"] == b["rng"]
        assert a["state"] != b["state"] and a["grads"] != b["grads"]
    for key, run in zip(PATHS, (original, arm, ref["mx"]), strict=True):
        yield from cross.measurements(tokens, seed, key, run)


def tables(rows):
    groups = {}
    for r in rows:
        key = (r["tokens"], r["view"], r["seed"], r["step"], r["path"])
        assert key not in groups
        groups[key] = r
    assert len(groups) == 360
    for t in cross.audit.POOLS:
        for v in ("native", "common"):
            for start in (800, 1000):
                for metric in ("loss", "accuracy_pct"):
                    y = {
                        k: [
                            mean(
                                groups[t, v, s, i, k][metric]
                                for i in range(start, 1001, 100)
                            )
                            for s in study.adam.SEEDS
                        ]
                        for k in PATHS
                    }
                    delta = [
                        d - b for b, d in zip(y["original"], y["direct"], strict=True)
                    ]
                    sign = -1 if metric == "loss" else 1
                    yield {
                        "tokens": t,
                        "view": v,
                        "from_step": start,
                        "metric": metric,
                        **{k: mean(a) for k, a in y.items()},
                        "change": mean(delta),
                        "sd": stdev(delta),
                        "improved": sum(d * sign > 0 for d in delta),
                        **{
                            f"delta_{s}": d
                            for s, d in zip(study.adam.SEEDS, delta, strict=True)
                        },
                    }


def report(root, verify_data=False):
    rows, times = [], []
    for tokens in cross.audit.POOLS:
        src = study.parent.ROOT / str(tokens)
        path = root / str(tokens)
        prior = load(src / "setup.json")
        list(cross.parent.validate(load(src / "cold.json"), prior, tokens))
        setup(
            tokens, load(path / "setup.json"), prior, load(src / "731.json")["selected"]
        )
        times.extend(timings(load(path / "timing.json"), tokens))
        for seed in study.adam.SEEDS:
            name = f"{seed}.json"
            rows.extend(
                scores(load(path / name), load(src / name), tokens, seed, verify_data)
            )
    summary = list(tables(rows))
    write(root / "scores.csv", rows)
    write(root / "summary.csv", summary)
    write(root / "timing.csv", times)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for row in report(args.root, args.verify_data):
        print(
            row["tokens"],
            row["view"],
            row["from_step"],
            row["metric"],
            round(row["change"], 6),
            row["improved"],
        )
