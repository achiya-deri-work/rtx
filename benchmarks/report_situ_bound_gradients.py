"""Compare one-at-a-time routed gradient substitutions against native NVFP4."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_bound_directions as cross
from . import train_situ_bound_gradients as study
from .report_nvfp4_tail import write

ROOT, load = study.ROOT, cross.load
PATHS = ("none", *study.KEYS, "all")
WINDOWS = ((600,), (800, 900, 1000), (1000,))


def check_setup(meta, prior, ref, mixed, tokens):
    assert all(meta[k] == prior[k] for k in ("tokens", "device", "torch", "plans"))
    assert meta["tokens"] == tokens
    assert same_sources(
        cross.source_keys(meta["sources"]),
        cross.source_keys(study.sources(5 if tokens == 4096 else 0)),
        "2164e140efa858909f2aa2aa26383414b073288050a39f18b008c3c740978200",
        "abab4c289a82f40dbd6e4bc407566e7ff0943b1db6b630e653379a36610bd1b0",
    )
    for key in ("none", "all"):
        study.verify(meta[key], ref["selected"], mixed["nv_mx"], key)


def scores(tokens, seed, trial, ref, mixed):
    assert trial["seed"] == ref["seed"] == mixed["seed"] == seed
    assert trial["hashes"] == ref["hashes"] == mixed["hashes"]
    arms = {"none": ref["selected"], "all": mixed["nv_mx"]}
    for key in study.KEYS:
        arm = trial[key]
        cross.check_history(arm)
        study.verify(arm, arms["none"], arms["all"], key)
        arms[key] = arm
    assert len({a["records"][-1]["state"] for a in arms.values()}) == len(PATHS)
    for key in PATHS:
        yield from cross.measurements(tokens, seed, key, arms[key])


def windows(rows, paths):
    for tokens in cross.audit.POOLS:
        for view in ("native", "common"):
            for seed in study.adam.SEEDS:
                group = [
                    r
                    for r in rows
                    if (r["tokens"], r["view"], r["seed"]) == (tokens, view, seed)
                ]
                by_step = {(r["step"], r["path"]): r for r in group}
                assert len(by_step) == len(group)
                assert set(by_step) == {
                    (s, k) for s in cross.audit.STEPS for k in paths
                }
                for steps in WINDOWS:
                    context = {
                        "tokens": tokens,
                        "view": view,
                        "first": steps[0],
                        "last": steps[-1],
                        "seed": seed,
                    }
                    yield context, [by_step[s, k] for s in steps for k in paths]


def tables(rows):
    pairs = []
    groups = {}
    for context, window in windows(rows, PATHS):
        seed = context.pop("seed")
        for metric in ("loss", "accuracy_pct"):
            y = {k: mean(r[metric] for r in window if r["path"] == k) for k in PATHS}
            for k in PATHS:
                info = dict(**context, metric=metric, path=k)
                delta = y[k] - y["none"]
                pairs.append(dict(**info, seed=seed, value=y[k], delta=delta))
                groups.setdefault(tuple(info.items()), []).append((y[k], delta))
    summary = []
    for group, values in groups.items():
        info = dict(group)
        raw, deltas = zip(*values, strict=True)
        sign = -1 if info["metric"] == "loss" else 1
        summary.append(
            dict(
                **info,
                mean=mean(raw),
                delta=mean(deltas),
                sd=stdev(deltas),
                improved=sum(sign * d > 0 for d in deltas),
            )
        )
    return pairs, summary


def sensitivity(rows):
    """Apply the identical two-order calculation to the two separate studies."""
    dense = Path("docs/nvfp4_goal/gradient_split/endpoints.csv")
    with dense.open() as f:
        data = list(csv.DictReader(f))
    arms = {"mx_mx": "mx", "mx_nv": "mx-nv", "nv_mx": "nv-mx", "nv_nv": "fixed"}
    for view, metric in (("native", "loss"), ("common", "common_loss")):
        for seed in (711, 712, 713):
            part = [
                r for r in data if int(r["seed"]) == seed and r["arm"] in arms.values()
            ]
            assert len(part) == len(arms)
            values = {r["arm"]: float(r[metric]) for r in part}
            y = {k: values[v] for k, v in arms.items()}
            yield dict(
                scope="dense",
                tokens=8192,
                view=view,
                first=600,
                last=600,
                seed=seed,
                **y,
                **cross.contrasts(y),
            )
    for context, window in windows(rows, cross.ARMS):
        y = {k: mean(r["loss"] for r in window if r["path"] == k) for k in cross.ARMS}
        yield dict(scope="routed", **context, **y, **cross.contrasts(y))


def report(root, verify_data=False):
    rows, original = [], []
    for tokens in cross.audit.POOLS:
        path = root / str(tokens)
        src = study.cross.ROOT / str(tokens)
        base = study.parent.ROOT / str(tokens)
        prior = load(base / "setup.json")
        list(cross.parent.validate(load(base / "cold.json"), prior, tokens))
        setup = load(src / "setup.json")
        ref = load(base / "731.json")
        cross.check_setup(setup, prior, ref, tokens)
        check_setup(
            load(path / "setup.json"), setup, ref, load(src / "731.json"), tokens
        )
        for seed in study.adam.SEEDS:
            name = f"{seed}.json"
            ref, mixed = load(base / name), load(src / name)
            original.extend(cross.scores(tokens, seed, mixed, ref, verify_data))
            rows.extend(scores(tokens, seed, load(path / name), ref, mixed))
    pairs, summary = tables(rows)
    write(root / "sensitivity.csv", list(sensitivity(original)))
    write(root / "scores.csv", rows)
    write(root / "pairs.csv", pairs)
    write(root / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--verify-data", action="store_true")
    args = parser.parse_args()
    for r in report(args.root, args.verify_data):
        if r["first"] == 800 and r["metric"] == "loss":
            print(
                r["tokens"], r["view"], r["path"], round(r["delta"], 6), r["improved"]
            )
