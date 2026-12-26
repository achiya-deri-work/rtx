"""Audit live E32 graph selection, exact training equivalence and paired quality."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from benchmarks.archive_sources import same_sources

from . import train_situ_bound as study
from .report_nvfp4_tail import write
from .report_situ_prepared import layer_samples

ROOT = study.ROOT
POOLS = (4096, 8192)
STEPS = tuple(range(100, study.STEPS + 1, 100))


def load(p):
    if p.is_file():
        return json.loads(p.read_bytes())
    with gzip.open(str(p) + ".gz", "rt") as f:
        return json.load(f)


def validate_setup(meta, tokens, cache=ROOT.parent):
    i = POOLS.index(tokens)
    idx = (5, 0)[i]
    prior = load(cache / f"e32_{tokens}_{i}" / "cold.json")
    assert meta["tokens"] == tokens and meta["device"] == prior["device"]
    assert same_sources(
        meta["sources"],
        study.sources(idx),
        "1398cd70ebcf1281177ab455dd122b192c5d145b47db95dda6fef4b2eeb1e9fb",
        "9847ffe3e3fb0fd9b556a6478965971ae43d9bd1a3162ab231b136db18f76826",
    )
    assert same_sources(
        prior["sources"],
        study.layer.sources(idx),
        "4c8a6c9a31f4ed4ffb72b5b6c5e5af8faca55f19d39743ec71dfdce6946f63b1",
        "62a3352c54fc03512d3588bcb7ea7b69336c9ee6c2450973280ae0bd5c9d3a30",
    )
    assert meta["torch"] == "2.15.0+cu132"
    assert len(meta["setup"]) == study.DEPTH
    workload = study.tune.PreparedWorkload(tokens, 512, 32, "adamw", 1)
    candidates = [study.label(p) for p in workload.candidates()]
    expected = study.label(study.tune.PreparedSchedule(**prior["selection"]["config"]))
    assert prior["selection"]["evaluated_trials"] == len(candidates)
    assert study.tune.select(layer_samples(prior, workload, bool(i)))[0] == expected
    rows = []
    for block, row in enumerate(meta["setup"]):
        cached = row["cached"]
        samples = row["samples"]
        assert cached == expected and set(samples) == set(candidates)
        winner, ratios = study.tune.select(
            {cached: samples[cached], **{p: samples[p] for p in candidates}}
        )
        assert winner == row["winner"]
        rows.append(
            {
                "tokens": tokens,
                "block": block,
                "cached": cached,
                "selected": winner,
                "vs_cached": median(ratios[winner]),
                "wins": sum(r > 1 for r in ratios[winner]),
                "median_ms": median(map(median, samples[winner])),
            }
        )
    return rows


def digest(s):
    assert isinstance(s, str) and len(bytes.fromhex(s)) == 32


def audit(run, tokens, seed, verify_data):
    assert run["seed"] == seed
    assert len(set(run["hashes"])) == len(run["hashes"]) == 2
    for h in run["hashes"]:
        digest(h)
    if verify_data:
        assert run["hashes"] == [
            study.corpus.digest(t) for t in study.data(seed, tokens, study.STEPS)
        ]
    assert run["selected"] == run["reference"]
    a, b = run["selected"], run["mx"]
    assert a["init"] == b["init"] and a["parameters"] == b["parameters"] == 49_106_700
    assert a["history"] != b["history"]
    digest(a["init"])
    rows = []
    for arm in (a, b):
        assert len(arm["history"]) == study.STEPS
        for h in arm["history"]:
            assert len(h) == study.DEPTH + 3 and all(math.isfinite(v) for v in h)
            assert h[0] > 0 and 0 <= h[1] <= 1 and all(v > 0 for v in h[2:])
        for k in ("state", "grads", "routes"):
            assert len({r[k] for r in arm["records"]}) == len(STEPS)
        for r in arm["records"]:
            for k in ("state", "grads", "routes", "rng"):
                digest(r[k])
    for step, r, s in zip(STEPS, a["records"], b["records"], strict=True):
        assert r["step"] == s["step"] == step
        for view in ("native", "common"):
            loss, acc = r[view]
            mx_loss, mx_acc = s[view]
            assert (
                0 < loss < math.inf
                and 0 < mx_loss < math.inf
                and 0 <= acc <= 1
                and 0 <= mx_acc <= 1
            )
            rows.append(
                {
                    "tokens": tokens,
                    "seed": seed,
                    "step": step,
                    "view": view,
                    "nv_loss": loss,
                    "mx_loss": mx_loss,
                    "delta_loss": loss - mx_loss,
                    "nv_acc_pct": acc * 100,
                    "mx_acc_pct": mx_acc * 100,
                    "delta_pp": (acc - mx_acc) * 100,
                }
            )
    return rows


def summarize(records):
    for tokens in POOLS:
        for view in ("native", "common"):
            for window, start in (("endpoint", study.STEPS), ("late", STEPS[-3])):
                selected = [
                    r
                    for r in records
                    if r["tokens"] == tokens
                    and r["view"] == view
                    and r["step"] >= start
                ]
                summary = {"tokens": tokens, "view": view, "window": window}
                for key in (
                    "nv_loss",
                    "mx_loss",
                    "delta_loss",
                    "nv_acc_pct",
                    "mx_acc_pct",
                    "delta_pp",
                ):
                    per_seed = [
                        mean(r[key] for r in selected if r["seed"] == seed)
                        for seed in study.SEEDS
                    ]
                    summary[key] = mean(per_seed)
                    if key.startswith("delta"):
                        summary[key + "_sd"] = stdev(per_seed)
                yield summary


def report(root, verify_data, cache=ROOT.parent):
    picks = []
    scores = []
    for tokens in POOLS:
        p = root / str(tokens)
        meta = load(p / "setup.json")
        picks.extend(validate_setup(meta, tokens, cache))
        seeds = [load(p / f"{s}.json") for s in study.SEEDS]
        for key in ("init", "train", "held"):
            vals = {
                d["selected"]["init"]
                if key == "init"
                else d["hashes"][int(key == "held")]
                for d in seeds
            }
            assert len(vals) == (1 if key == "held" else len(seeds))
        for run, seed in zip(seeds, study.SEEDS, strict=True):
            scores.extend(audit(run, tokens, seed, verify_data))
    summary = list(summarize(scores))
    write(root / "selections.csv", picks)
    write(root / "scores.csv", scores)
    write(root / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--verify-data", action="store_true")
    ap.add_argument("--cache", type=Path, default=ROOT.parent)
    a = ap.parse_args()
    for r in report(a.root, a.verify_data, a.cache):
        print(
            r["tokens"],
            r["view"],
            r["window"],
            round(r["delta_loss"], 6),
            round(r["delta_pp"], 4),
        )
