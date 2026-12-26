"""Audit constant aggregate RMS and compare its allocation across expert matrices."""

import argparse
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_muon_exact as prior
from . import report_situ_muon_rms as baseline
from . import train_situ_muon_global as study
from .report_nvfp4_tail import write

load, ROOT, cross = prior.load, study.ROOT, prior.cross
RULES = ("shape", "global", "exact")
PRECISIONS = ("nv", "mx")


def shape_steps(t, key):
    data = load(baseline.ROOT / str(t) / f"{key}.json")
    baseline.check(data, t)
    values = {
        (step, layer, k): [r[2] for r in rows] for step, layer, k, rows in data["rows"]
    }
    for s in study.exact.study.STEPS:
        v = []
        for layer in range(6):
            for gate, up in zip(
                values[s, layer, "gate"], values[s, layer, "up"], strict=True
            ):
                v.extend((gate, up))
            v.extend(values[s, layer, "down"])
        yield s, v


def check_probes(probes, t, seed, label, original=None):
    assert set(probes) == {str(s) for s in study.exact.study.STEPS}
    for s in study.exact.study.STEPS:
        v = probes[str(s)]
        assert len(v) == 576 and all(0 < x < math.inf for x in v)
        target = study.exact.LR * 0.2
        rms = math.sqrt(mean(x * x for x in v))
        assert (
            abs(rms - target) < 1e-9
            and min(v) < target - 1e-9
            and max(v) > target + 1e-9
        )
        # Per block, 32 alternating pairs of gate and up, then 32 downs.
        labels = (["gate", "up"] * 32 + ["down"] * 32) * 6
        factor = ""
        if original is not None:
            old = original[s]
            factor = target / math.sqrt(mean(x * x for x in old))
            if s == 1:
                # Same initialization and gradients, before trajectories diverge.
                assert (
                    max(abs(x * factor - y) for x, y in zip(old, v, strict=True)) < 1e-9
                )
        yield {
            "cosine_if_equalized": mean(v) / rms,
            "target_over_shape_rms": factor,
            "tokens": t,
            "seed": seed,
            "precision": label,
            "step": s,
            "aggregate": rms,
            "min": min(v),
            "max": max(v),
            "cv": stdev(v) / mean(v),
            **{
                name: mean(x for x, k in zip(v, labels, strict=True) if k == name)
                for name in ("gate", "up", "down")
            },
        }


def scores(t, seed, trial, ref, probes):
    assert trial["seed"] == seed and trial["hashes"] == ref["hashes"]
    for key, label in zip(study.exact.MODES, PRECISIONS, strict=True):
        a, b = trial[key], ref[key]
        cross.check_history(a)
        assert a["init"] == b["init"] and a["parameters"] == b["parameters"]
        assert a["history"][0] == b["history"][0]
        for x, y in zip(a["records"], b["records"], strict=True):
            assert x["rng"] == y["rng"] and x["state"] != y["state"]
        original = dict(shape_steps(t, key)) if seed == baseline.study.SEED else None
        probes.extend(check_probes(trial["probes"][key], t, seed, label, original))
        yield from cross.measurements(t, seed, label + "_global", a)


def effects(rows):
    points = {
        (r["tokens"], r["seed"], r["view"], r["step"], r["path"]): r for r in rows
    }
    assert len(points) == len(rows) == 720
    paths = [p + "_" + rule for p in PRECISIONS for rule in RULES]
    for t, view, metric, start in itertools.product(
        cross.audit.POOLS, ("native", "common"), ("loss", "accuracy_pct"), (800, 1000)
    ):
        by_seed = []
        for seed in study.adam.SEEDS:
            v = {
                k: mean(
                    points[t, seed, view, s, k][metric] for s in range(start, 1001, 100)
                )
                for k in paths
            }
            for rule in RULES:
                v["gap_" + rule] = v["nv_" + rule] - v["mx_" + rule]
            for p in (*PRECISIONS, "gap"):
                for a, b in itertools.combinations(RULES, 2):
                    v[f"{p}_{b}_minus_{a}"] = v[p + "_" + b] - v[p + "_" + a]
            by_seed.append(v)
        for key in by_seed[0]:
            values = [v[key] for v in by_seed]
            yield {
                "tokens": t,
                "view": view,
                "metric": metric,
                "start": start,
                "effect": key,
                "mean": mean(values),
                "sd": stdev(values),
                "lower": sum(v < 0 for v in values) if "_minus_" in key else "",
                **{
                    f"seed{s}": v for s, v in zip(study.adam.SEEDS, values, strict=True)
                },
            }


def report(root, verify_data=False):
    rows, probes = [], []
    for t in cross.audit.POOLS:
        src = study.parent.ROOT / str(t)
        exact = prior.ROOT / str(t)
        path = root / str(t)
        orig = load(src / "setup.json")
        list(cross.parent.validate(load(src / "cold.json"), orig, t))
        prior.setup(load(exact / "setup.json"), orig, load(src / "731.json"), t)
        meta = load(path / "setup.json")
        assert same_sources(
            meta["sources"],
            study.sources(5 if t == 4096 else 0),
            "38a2d7c0972d3c6f7241040631b304034f6cdae215d02ee7867a709abe4a7316",
            "78122293919eeeeead375aec8a34f974b7523bb6e5b4369763c547990bab7c27",
        )
        prior.setup(
            dict(meta, sources=meta["sources"]["exact"]),
            orig,
            load(exact / "731.json"),
            t,
        )
        for seed in study.adam.SEEDS:
            name = f"{seed}.json"
            ref = load(exact / name)
            rows.extend(prior.scores(t, seed, ref, load(src / name), verify_data))
            rows.extend(scores(t, seed, load(path / name), ref, probes))
    summary = list(effects(rows))
    write(root / "scores.csv", rows)
    write(root / "summary.csv", summary)
    write(root / "probes.csv", probes)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for row in report(args.root, args.verify_data):
        if row["view"] == "native" and row["start"] == 800:
            print(
                row["tokens"],
                row["metric"],
                row["effect"],
                round(row["mean"], 6),
                row["lower"],
            )
