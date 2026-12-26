"""Audit both counterfactuals and compute within-seed E32 precision contrasts."""

import argparse
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_bound_muon as parent
from . import train_situ_bound_directions as study
from .report_nvfp4_tail import write

load = parent.load
audit = parent.audit
ROOT = study.ROOT
ARMS = ("mx_mx", "mx_nv", "nv_mx", "nv_nv")


def source_keys(manifest):
    """The capture hashed __file__ under an absolute key. Keep its relative name and digest."""
    if not isinstance(manifest, dict):
        return manifest
    result = {}
    for name, value in manifest.items():
        path = Path(name)
        if path.is_absolute() and path.parent.name == "benchmarks":
            name = str(Path("benchmarks") / path.name)
        assert name not in result
        result[name] = source_keys(value)
    return result


def check_setup(meta, prior, controls, tokens):
    assert meta["tokens"] == prior["tokens"] == tokens
    assert all(meta[k] == prior[k] for k in ("device", "torch"))
    assert same_sources(
        source_keys(meta["sources"]),
        source_keys(study.sources(5 if tokens == 4096 else 0)),
        "2ccaa0aba166c22dd639f40295ed8c6b27a909d82e99293d3a75fd4d796ae05d",
        "d6b9cfe1062cf8a3f36a51b046afc21362fa934ea49fca00ca8805969250240c",
    )
    assert meta["plans"] == [r["winner"] for r in prior["setup"]]
    for k in ("mx_mx", "nv_nv"):
        assert len(meta[k]["records"]) == 1
        study.validate(meta[k], controls, k)
        audit.digest(meta[k]["records"][0]["state"])


def check_arm(arm, controls, key):
    study.validate(arm, controls, key)
    check_history(arm)


def check_history(arm):
    assert len(arm["history"]) == study.adam.STEPS
    assert [r["step"] for r in arm["records"]] == list(audit.STEPS)
    for h in arm["history"]:
        assert len(h) == study.adam.DEPTH + 3 and all(math.isfinite(x) for x in h)
        assert h[0] > 0 and 0 <= h[1] <= 1 and all(x > 0 for x in h[2:])
    for field in ("state", "routes", "grads"):
        assert len({r[field] for r in arm["records"]}) == len(audit.STEPS)
        for r in arm["records"]:
            audit.digest(r[field])
    for r in arm["records"]:
        for view in ("native", "common"):
            loss, acc = r[view]
            assert 0 < loss < math.inf and 0 <= acc <= 1


def scores(tokens, seed, trial, ref, verify_data=False):
    audit.audit(ref, tokens, seed, verify_data)
    assert trial["seed"] == seed and ref["hashes"] == trial["hashes"]
    for k in study.KEYS:
        check_arm(trial[k], ref, k)
    for k, arm in (
        ("mx_mx", ref["mx"]),
        ("nv_nv", ref["selected"]),
        *((k, trial[k]) for k in study.KEYS),
    ):
        yield from measurements(tokens, seed, k, arm)


def measurements(tokens, seed, k, arm):
    for rec in arm["records"]:
        for view in ("native", "common"):
            loss, acc = rec[view]
            yield {
                "tokens": tokens,
                "seed": seed,
                "step": rec["step"],
                "view": view,
                "path": k,
                "loss": loss,
                "accuracy_pct": 100 * acc,
            }


def contrasts(y):
    mm, mn, nm, nn = (y[k] for k in ARMS)
    return {
        "total": nn - mm,
        "forward_with_mx_backward": nm - mm,
        "forward_with_nv_backward": nn - mn,
        "backward_with_mx_forward": mn - mm,
        "backward_with_nv_forward": nn - nm,
        "forward_average": ((nm - mm) + (nn - mn)) / 2,
        "backward_average": ((mn - mm) + (nn - nm)) / 2,
        "interaction": nn - mn - nm + mm,
    }


def tables(rows):
    expected = set(
        itertools.product(
            audit.POOLS, study.adam.SEEDS, audit.STEPS, ("native", "common"), ARMS
        )
    )
    keys = {(r["tokens"], r["seed"], r["step"], r["view"], r["path"]) for r in rows}
    assert keys == expected and len(rows) == len(keys)
    summary = []
    paired = []
    for tokens in audit.POOLS:
        for view in ("native", "common"):
            for start in (1000, 800):
                for metric in ("loss", "accuracy_pct"):
                    context = {
                        "tokens": tokens,
                        "view": view,
                        "from_step": start,
                        "metric": metric,
                    }
                    seeds = []
                    for seed in study.adam.SEEDS:
                        selected = [
                            r
                            for r in rows
                            if r["tokens"] == tokens
                            and r["view"] == view
                            and r["seed"] == seed
                            and r["step"] >= start
                        ]
                        y = {}
                        for k in ARMS:
                            part = [r for r in selected if r["path"] == k]
                            assert sorted(r["step"] for r in part) == list(
                                range(start, 1001, 100)
                            )
                            y[k] = mean(r[metric] for r in part)
                        results = {**y, **contrasts(y)}
                        paired.append({**context, "seed": seed, **results})
                        seeds.append(results)
                    for k in seeds[0]:
                        values = [r[k] for r in seeds]
                        summary.append(
                            {
                                **context,
                                "effect": k,
                                "mean": mean(values),
                                "sd": stdev(values),
                                "positive": sum(x > 0 for x in values),
                            }
                        )
    return paired, summary


def report(root, verify_data=False):
    rows = []
    for tokens in audit.POOLS:
        path = root / str(tokens)
        src = study.parent.ROOT / str(tokens)
        prior = load(src / "setup.json")
        list(parent.validate(load(src / "cold.json"), prior, tokens))
        check_setup(load(path / "setup.json"), prior, load(src / "731.json"), tokens)
        for seed in study.adam.SEEDS:
            name = f"{seed}.json"
            rows.extend(
                scores(tokens, seed, load(path / name), load(src / name), verify_data)
            )
    pairs, summary = tables(rows)
    write(root / "scores.csv", rows)
    write(root / "effects.csv", pairs)
    write(root / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--verify-data", action="store_true")
    args = parser.parse_args()
    for r in report(args.root, args.verify_data):
        if r["from_step"] == 1000 and r["metric"] == "loss":
            print(
                r["tokens"], r["view"], r["effect"], round(r["mean"], 6), r["positive"]
            )
