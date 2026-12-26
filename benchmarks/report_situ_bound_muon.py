"""Check Muon graph decisions and paired precision effects against expert AdamW."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median, stdev

from benchmarks.archive_sources import same_sources

from . import plot_situ_bound as plots
from . import report_situ_bound as audit
from . import train_situ_bound_muon as study
from .report_nvfp4_tail import write

load = audit.load
ROOT = study.ROOT


def validate(cold, hot, tokens):
    idx = 5 if tokens == 4096 else 0
    work = study.workload(tokens)
    plans = work.candidates()
    assert cold["sources"] == hot["sources"] and same_sources(
        hot["sources"],
        study.sources(idx),
        "5ad3e403ed87d19fe6446f9c9e80f844bfeff4fab1d181343f6342060d6105a8",
        "8a55cbb2b937e06000ca17beefa9a18544d24eb5bcc4f9ce8e5ed127ad50a290",
    )
    assert cold["workload"] == asdict(work)
    assert cold["device"] == hot["device"]
    assert hot["tokens"] == tokens and len(hot["setup"]) == study.adam.DEPTH
    a, b = cold["selection"], hot["selection"]
    assert (
        a["evaluated_trials"] == 6
        and b["evaluated_trials"] == 0
        and b["session_id"] == "cache"
    )
    assert all(
        a[k] == b[k] for k in ("context_id", "config", "winner_decision", "median_ms")
    )
    samples = audit.layer_samples(cold, work, idx == 0)
    cached, ratios = study.tune.select(samples)
    assert cached == study.label(study.tune.PreparedSchedule(**a["config"]))
    assert a["median_ms"] == median(map(median, samples[cached]))
    assert a["winner_decision"]["ratios"] == {
        study.tune.stable_id(asdict(p)): ratios[study.label(p)] for p in plans
    }
    for i, row in enumerate(hot["setup"]):
        assert (
            row["cached"] == cached
            and samples.keys() == row["samples"].keys() == row["confirm"].keys()
        )
        search = {p: row["samples"][p] for p in samples}
        win, scores = study.tune.select({cached: search[cached], **search})
        assert win == row["winner"]
        _, confirm = study.tune.select(
            {cached: row["confirm"][cached], **row["confirm"]}
        )
        best = max(confirm, key=lambda k: median(confirm[k]))
        yield {
            "tokens": tokens,
            "block": i,
            "cached": cached,
            "selected": win,
            "vs_cached": median(scores[win]),
            "wins": sum(r > 1 for r in scores[win]),
            "median_ms": median(map(median, search[win])),
            "confirm_best": best,
            "confirm_vs_cached": median(confirm[win]),
            "cached_regret_pct": 100 * (median(confirm[best]) - 1),
            "regret_pct": 100 * (median(confirm[best]) / median(confirm[win]) - 1),
        }


def paired(trial, prior, tokens, seed, verify_data):
    assert trial["hashes"] == prior["hashes"]
    scores = audit.audit(trial, tokens, seed, verify_data)
    baseline = audit.audit(prior, tokens, seed, False)
    for k in ("selected", "mx"):
        a, b = trial[k], prior[k]
        assert a["init"] == b["init"] and a["history"][0] == b["history"][0]
        assert a["history"] != b["history"]
        for x, y in zip(a["records"], b["records"], strict=True):
            assert x["rng"] == y["rng"] and x["state"] != y["state"]
    for m, a in zip(scores, baseline, strict=True):
        yield {
            **m,
            "adam_delta_loss": a["delta_loss"],
            "adam_delta_pp": a["delta_pp"],
            "effect_loss": m["delta_loss"] - a["delta_loss"],
            "effect_pp": m["delta_pp"] - a["delta_pp"],
            "nv_muon_vs_adam": m["nv_loss"] - a["nv_loss"],
            "mx_muon_vs_adam": m["mx_loss"] - a["mx_loss"],
        }


def norm_windows(run, tokens, optimizer):
    for k in ("selected", "mx"):
        hist = run[k]["history"]
        for end in audit.STEPS:
            window = hist[end - 100 : end]
            dense = [r[2] for r in window]
            banks = [r[3:] for r in window]
            routed = [v for row in banks for v in row]
            yield {
                "tokens": tokens,
                "seed": run["seed"],
                "optimizer": optimizer,
                "precision": "nv" if k == "selected" else "mx",
                "step": end,
                "other_preclip_mean": mean(dense),
                "other_preclip_max": max(dense),
                "other_above_one": sum(x > 1 for x in dense),
                "routed_preclip_mean": mean(routed),
                "routed_preclip_max": max(routed),
                "routed_above_one": sum(x > 1 for x in routed),
                **{
                    f"block_{i}_mean": mean(col)
                    for i, col in enumerate(zip(*banks, strict=True))
                },
            }


def report(root, verify_data=False):
    norms = []
    picks = []
    scores = []
    for t in audit.POOLS:
        folder = root / str(t)
        control = audit.ROOT / str(t)
        hot = load(folder / "setup.json")
        prior = load(control / "setup.json")
        audit.validate_setup(prior, t)
        assert hot["device"] == prior["device"] and hot["torch"] == prior["torch"]
        picks.extend(validate(load(folder / "cold.json"), hot, t))
        for seed in study.adam.SEEDS:
            file = f"{seed}.json"
            trial, adamw = load(folder / file), load(control / file)
            scores.extend(paired(trial, adamw, t, seed, verify_data))
            norms.extend(norm_windows(trial, t, "expert_muon"))
            norms.extend(norm_windows(adamw, t, "adamw"))
    rows = list(audit.summarize(scores))
    for row in rows:
        start = audit.STEPS[-1 if row["window"] == "endpoint" else -3]
        subset = [
            r
            for r in scores
            if r["tokens"] == row["tokens"]
            and r["view"] == row["view"]
            and r["step"] >= start
        ]
        for k in (
            "adam_delta_loss",
            "adam_delta_pp",
            "effect_loss",
            "effect_pp",
            "nv_muon_vs_adam",
            "mx_muon_vs_adam",
        ):
            values = [
                mean(r[k] for r in subset if r["seed"] == s) for s in study.adam.SEEDS
            ]
            row[k] = mean(values)
            if k.startswith("effect"):
                row[k + "_sd"] = stdev(values)
    write(root / "norms.csv", norms)
    write(root / "scores.csv", scores)
    write(root / "selections.csv", picks)
    write(root / "summary.csv", rows)
    (root / "index.html").write_text(plots.render(root, expert_muon=True))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--verify-data", action="store_true")
    args = ap.parse_args()
    for r in report(args.root, args.verify_data):
        print(
            r["tokens"],
            r["view"],
            r["window"],
            round(r["delta_loss"], 6),
            round(r["effect_loss"], 6),
        )
