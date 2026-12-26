"""Verify matched E32 clipping interventions and tabulate quality and norm shares."""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_bound_muon as original
from . import train_situ_bound_clip as study
from .report_nvfp4_tail import write

audit = original.audit
load = original.load
ROOT = study.ROOT


def check_setup(meta, prior, tokens):
    assert meta["tokens"] == prior["tokens"] == tokens
    assert all(meta[k] == prior[k] for k in ("device", "torch"))
    assert same_sources(
        meta["sources"],
        study.sources(5 if tokens == 4096 else 0),
        "50b65c3793c2627041ce639631a3627cd7db49c2b0e7c759fda7e31704a84df8",
        "a80500154577192dbeef2e029f82bb62743b78e91532490e90eeec20d0d8e916",
    )
    assert meta["limit"] == study.LIMIT and meta["warm"] == study.WARM
    assert meta["plans"] == [r["winner"] for r in prior["setup"]]


def check_arm(arm, ref):
    h = arm["history"]
    first = study.unchanged_steps(ref["history"])
    assert first == arm["first_clip"] and study.WARM < first <= study.adam.STEPS
    assert arm["init"] == ref["init"] and arm["parameters"] == ref["parameters"]
    assert len(h) == study.adam.STEPS and h[:first] == ref["history"][:first]
    assert arm["records"][0] == ref["records"][0]
    assert set(arm["groups"]) == set(arm["squared"]) == set(study.FAMILIES)
    names = []
    for k, group in arm["groups"].items():
        assert group and all(study.family(s) == k for s in group)
        names.extend(group)
        assert len(arm["squared"][k]) == len(h)
    assert len(names) == len(set(names)) == 74
    assert [len(arm["groups"][k]) for k in study.FAMILIES] == [1, 25, 6, 6, 24, 12]
    for i, r in enumerate(h):
        assert len(r) == 3 + study.adam.DEPTH and all(math.isfinite(x) for x in r)
        assert r[0] > 0 and 0 <= r[1] <= 1 and min(r[2:]) > 0
        parts = [v[i] for v in arm["squared"].values()]
        assert all(0 <= v < math.inf for v in parts)
        assert math.isclose(math.sqrt(sum(parts)), r[2], rel_tol=1e-5, abs_tol=1e-7)
    for x, y in zip(arm["records"], ref["records"], strict=True):
        assert x["step"] == y["step"] and x["rng"] == y["rng"]
        for k in ("state", "grads", "routes"):
            audit.digest(x[k])
        if x["step"] < first:
            assert x == y
        for view in ("native", "common"):
            loss, acc = x[view]
            assert 0 < loss < math.inf and 0 <= acc <= 1


def paired(tokens, seed, trial, ref, verify_data):
    control = audit.audit(ref, tokens, seed, verify_data)
    assert trial["hashes"] == ref["hashes"] and trial["seed"] == seed
    for k in study.KEYS:
        check_arm(trial[k], ref[k])
    nv, mx = (trial[k] for k in study.KEYS)
    assert nv["groups"] == mx["groups"]
    for r in control:
        i = audit.STEPS.index(r["step"])
        a, b = nv["records"][i][r["view"]]
        c, d = mx["records"][i][r["view"]]
        yield {
            **r,
            "loose_nv_loss": a,
            "loose_mx_loss": c,
            "loose_nv_acc_pct": b * 100,
            "loose_mx_acc_pct": d * 100,
            "loose_delta_loss": a - c,
            "loose_delta_pp": (b - d) * 100,
            "nv_change": a - r["nv_loss"],
            "mx_change": c - r["mx_loss"],
            "nv_pp": 100 * b - r["nv_acc_pct"],
            "mx_pp": 100 * d - r["mx_acc_pct"],
            "gap_change": a - c - r["delta_loss"],
            "gap_pp": (b - d) * 100 - r["delta_pp"],
        }


def reduction(x, threshold):
    return max(0, 1 - threshold / (x + 1e-6))


def diagnostics(tokens, seed, trial, ref):
    for k in study.KEYS:
        arm = trial[k]
        for begin, end in ((0, 100), (100, 400), (400, 1000), (100, 1000)):
            original_norms = [r[2] for r in ref[k]["history"][begin:end]]
            norms = [r[2] for r in arm["history"][begin:end]]
            threshold = study.limit(begin + 1)
            above = [i for i in range(begin, end) if arm["history"][i][2] > 1]
            weights = {
                group: sum(v[i] for i in above) for group, v in arm["squared"].items()
            }
            total = sum(weights.values())
            yield {
                "tokens": tokens,
                "seed": seed,
                "arm": k,
                "start": begin + 1,
                "end": end,
                "first_intervention": arm["first_clip"],
                "control_clips": sum(v > 1 for v in original_norms),
                "loose_clips": sum(v > threshold for v in norms),
                "control_mean_reduction": mean(reduction(v, 1) for v in original_norms),
                "loose_mean_reduction": mean(reduction(v, threshold) for v in norms),
                "loose_above_one": len(above),
                "above_one_sum_squares": total,
                **{
                    "above_one_without_" + g: sum(
                        sum(values[i] for k, values in arm["squared"].items() if k != g)
                        > 1
                        for i in above
                    )
                    for g in study.FAMILIES
                },
                **{
                    g + "_share": v / total if total else None
                    for g, v in weights.items()
                },
            }


def summarize(scores):
    for tokens in audit.POOLS:
        for view in ("native", "common"):
            for window, start in (("endpoint", 1000), ("late", 800)):
                selected = [
                    r
                    for r in scores
                    if r["tokens"] == tokens
                    and r["view"] == view
                    and r["step"] >= start
                ]
                out = {"tokens": tokens, "view": view, "window": window}
                for k in selected[0]:
                    if k in ("tokens", "seed", "step", "view"):
                        continue
                    values = [
                        mean(r[k] for r in selected if r["seed"] == s)
                        for s in study.adam.SEEDS
                    ]
                    out[k] = mean(values)
                    if k in ("nv_change", "mx_change", "gap_change", "gap_pp"):
                        out[k + "_sd"] = stdev(values)
                        out[k + "_lower"] = sum(v < 0 for v in values)
                yield out


def report(root, verify_data=False):
    scores = []
    norms = []
    for tokens in audit.POOLS:
        p = root / str(tokens)
        base = study.parent.ROOT / str(tokens)
        prior = load(base / "setup.json")
        list(original.validate(load(base / "cold.json"), prior, tokens))
        check_setup(load(p / "setup.json"), prior, tokens)
        for seed in study.adam.SEEDS:
            ref = load(base / f"{seed}.json")
            trial = load(p / f"{seed}.json")
            scores.extend(paired(tokens, seed, trial, ref, verify_data))
            norms.extend(diagnostics(tokens, seed, trial, ref))
    summary = list(summarize(scores))
    write(root / "scores.csv", scores)
    write(root / "summary.csv", summary)
    write(root / "norms.csv", norms)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for r in report(args.root, args.verify_data):
        print(
            r["tokens"],
            r["view"],
            r["window"],
            *[round(r[k], 6) for k in ("nv_change", "mx_change", "gap_change")],
        )
