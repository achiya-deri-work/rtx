"""Audit E128 normalized Muon pairs and estimate within-seed changes."""

import argparse
import itertools
import math
from pathlib import Path
from statistics import mean, median, stdev

from benchmarks.archive_sources import same_sources

from . import compare_situ_wide_rms as clock
from . import report_situ_holdout as base
from . import train_situ_wide_rms as study
from .report_nvfp4_tail import write

parent = study.parent
ROOT = study.ROOT
load = base.load


def check(d, old, seed, verify_data=False):
    base.audit(old, "muon", seed, verify_data, archived=True)
    assert same_sources(
        d["sources"],
        study.signatures(),
        "0083010e051dad0d0db7707f324b325f9071925538b60fd05b7d342f68b9c593",
    )
    subset = {k: d["sources"][k] for k in old["sources"]}
    base.audit(dict(d, sources=subset), "muon", seed, verify_data, archived=True)
    for k in ("device", "seed", "hashes", "torch", "init", "opt"):
        assert d[k] == old[k]
    for p in ("nv", "mx"):
        assert d["captures"][p + "_gu"] == d["captures"][p + "_down"] >= 4
    for key in base.ARMS:
        a, b = d["history"][key], old["history"][key]
        assert a[0] == b[0] and a[1:] != b[1:]


def changes(rows):
    def avg(rule, seed, window, split, key):
        selected = [
            row[key]
            for row in rows
            if row["rule"] == rule
            and row["split"] == split
            and row["seed"] == seed
            and (window == "late" or row["step"] == 3000)
        ]
        assert len(selected) == (5 if window == "late" else 1)
        return mean(selected)

    for split, window, view, metric in itertools.product(
        parent.SPLITS,
        ("late", "end"),
        (*parent.VIEWS, "baseline"),
        ("loss", "accuracy"),
    ):
        factor = 1 if metric == "loss" else 100
        a, b = (
            [
                factor * avg(rule, seed, window, split, view + "_" + metric)
                for seed in parent.SEEDS
            ]
            for rule in ("shape", "rms")
        )
        v = [y - x for x, y in zip(a, b, strict=True)]
        yield {
            "split": split,
            "window": window,
            "view": view,
            "metric": metric,
            "shape": mean(a),
            "rms": mean(b),
            "delta": mean(v),
            "sd": stdev(v),
            "favorable": sum(x < 0 if factor == 1 else x > 0 for x in v),
            **{f"s{seed}": x for seed, x in zip(parent.SEEDS, v, strict=True)},
        }


def validate_clock(data, old, d):
    assert same_sources(
        data["sources"],
        study.signatures(),
        "0083010e051dad0d0db7707f324b325f9071925538b60fd05b7d342f68b9c593",
    )
    assert data["script"] == parent.control.signature(Path(clock.__file__))
    assert data["seed"] == clock.SEED and data["device"] != d["device"]
    for k in ("torch", "init", "hashes", "seed"):
        assert data[k] == old[k] == d[k]
    assert len(data["hardware"]) == 4 and all(
        data["device"] in s for s in data["hardware"]
    )
    assert set(data["setup"]) == set(clock.KEYS) and all(
        v > 0 for v in data["setup"].values()
    )
    pos = dict.fromkeys(clock.KEYS, 100)
    expected = [(g, k) for g in range(4) for k in clock.order(g)]
    for row, (g, k) in zip(data["rows"], expected, strict=True):
        pos[k] += clock.COUNT
        assert row["key"] == k and row["group"] == g and row["step"] == pos[k]
        assert len(row["phase_ms"]) == 3
        assert all(
            0 < x < math.inf for x in (*row["phase_ms"], row["wall_ms"], row["gpu_ms"])
        )
    for k in clock.KEYS:
        assert pos[k] == 900
        ref = old if k.endswith("shape") else d
        arm = "packed" if k.startswith("nv") else "baseline"
        assert data["history"][k] == ref["history"][arm][: pos[k]]
        assert data["eval"][k] == ref["records"][8][arm]["scores"]["primary"]["native"]


def pairs(data):
    for a, b in (
        ("nv_shape", "nv_rms"),
        ("mx_shape", "mx_rms"),
        ("mx_shape", "nv_shape"),
        ("mx_rms", "nv_rms"),
    ):
        for metric in ("wall_ms", "gpu_ms", "forward", "backward", "optimizer"):

            def values(key, g, metric=metric):
                return [
                    r[metric]
                    if metric.endswith("_ms")
                    else r["phase_ms"][
                        ("forward", "backward", "optimizer").index(metric)
                    ]
                    for r in data["rows"]
                    if r["key"] == key and r["group"] == g
                ]

            sa, sb = ([values(key, g) for g in range(4)] for key in (a, b))
            assert all(len(x) == 4 for x in sa + sb)
            ratios = [median(x) / median(y) for x, y in zip(sa, sb, strict=True)]
            yield {
                "control": a,
                "trial": b,
                "metric": metric,
                "paired_speedup": median(ratios),
                "trial_wins": sum(r > 1 for r in ratios),
                **{f"group{i}": r for i, r in enumerate(ratios)},
                **{
                    f"{k}_p{q}": base.quantile(
                        list(itertools.chain.from_iterable(seq)), q / 100
                    )
                    for k, seq in (("a", sa), ("b", sb))
                    for q in (50, 95, 99)
                },
            }


def time_to_control(old, trial):
    """Exploratory paired stopping point, rounded to an observed evaluation."""
    a, b = (list(base.trajectory(d)) for d in (old, trial))
    for arm in base.ARMS:
        loss = arm + "_val_loss"
        acc = arm + "_val_accuracy"
        clock_key = arm + "_elapsed_gpu_s"
        # Require both conditions at every remaining measured checkpoint.
        # When the target is missed, leave the crossing time censored.
        first = None
        for row in reversed(b):
            if row[loss] > a[-1][loss] or row[acc] < a[-1][acc]:
                break
            first = row
        yield {
            "seed": old["seed"],
            "arm": arm,
            "shape_end_loss": a[-1][loss],
            "shape_end_acc_pct": 100 * a[-1][acc],
            "shape_gpu_s": a[-1][clock_key],
            "rms_step": first["step"] if first else "",
            "rms_gpu_s": first[clock_key] if first else "",
            "rms_targets": first["step"] * base.TARGETS if first else "",
            "rms_loss": first[loss] if first else "",
            "rms_acc_pct": 100 * first[acc] if first else "",
            "speedup": a[-1][clock_key] / first[clock_key] if first else "",
        }


def report(root, verify_data=False):
    controls = [
        load(parent.packed.packed.paths("muon", s)["mx"]) for s in parent.control.SEEDS
    ]
    margins = parent.control.frozen(controls)
    assert margins == load(parent.control.ROOT / "muon/margins.json")
    out = {k: [] for k in ("scores", "summary", "timing", "matched_time", "trajectory")}
    ids = set()
    for seed in parent.SEEDS:
        filename = f"muon{seed}.json"
        old = load(parent.ROOT / filename)
        d = load(root / filename)
        check(d, old, seed, verify_data)
        ids.add((d["init"], d["hashes"]["train"]))
        out.setdefault("time_to_control", []).extend(time_to_control(old, d))
        if seed == clock.SEED:
            data = load(root / "paired.json")
            validate_clock(data, old, d)
            out["paired"] = list(pairs(data))
        for rule, result in (("shape", old), ("rms", d)):
            rows = list(base.trajectory(result))
            for key, values in (
                ("scores", base.evaluations(result)),
                ("trajectory", rows),
                ("timing", base.timing(result, rows)),
                ("matched_time", base.matched_time(rows)),
            ):
                out[key].extend({"rule": rule, **row} for row in values)
    assert len({i for i, _ in ids}) == len({h for _, h in ids}) == 3
    for rule, split in itertools.product(("shape", "rms"), parent.SPLITS):
        entries = [
            r for r in out["scores"] if r["split"] == split and r["rule"] == rule
        ]
        for row in base.summary(
            "muon", entries, margins, seeds=parent.SEEDS, views=parent.VIEWS
        ):
            out["summary"].append({"rule": rule, "split": split, **row})
    out["changes"] = list(changes(out["scores"]))
    for k, v in out.items():
        write(root / (k + ".csv"), v)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    result = report(args.root, args.verify_data)
    for r in result["changes"]:
        if r["view"] in ("baseline", "native"):
            print(
                *(r[k] for k in ("split", "window", "view", "metric")),
                *[
                    round(r[k], 6)
                    for k in ("shape", "rms", "delta", "sd", "s721", "s722", "s723")
                ],
            )
