"""Check D512 transfer runs, including fresh masking and every timing group."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from .report_e32_stack import distribution, ratio
from .report_e32_traces import write
from .report_situ_angle import order

ROOT = Path("docs/nvfp4_goal/masked_dense/joint_rotation/transfer")
LOCKED = {"adamw": "n1", "muon": "n2"}
SEEDS = (751, 752, 753)


def check(d, opt, seed):
    c = LOCKED[opt]
    keys = ("mx", "s16", c)
    assert d["opt"] == opt and d["choice"] == c and d["seed"] == seed
    assert d["steps"] == 1500 and d["reverse"] == bool((seed + int(opt == "muon")) % 2)
    assert (
        d["plans"]
        == sha256(
            (ROOT.parents[1] / "refresh/overlap/plans.json").read_bytes()
        ).hexdigest()
    )
    task = d["task"]
    assert task["mask_seed"] == seed + 8000 and task["validation_seed"] == 19873
    assert (
        task["targets_per_step"] == 1232
        and task["objective"] == "bidirectional_masked_bytes"
    )
    assert d["extra"]["seed"] == 19875 and d["extra"]["targets"] == 315392
    assert (
        d["extra"]["start"] >= 1500 * 8192
        and d["extra"]["stop"] - d["extra"]["start"] == 256 * 8192
    )
    assert set(d["history"]) == set(d["final"]) == set(keys)
    assert d["history"]["s16"][0][:2] == d["history"][c][0][:2]
    assert d["history"]["s16"][0][2] != d["history"][c][0][2]
    assert d["final"]["mx"]["common"] == d["final"]["mx"]["native"]
    assert d["final"]["s16"]["rng"] == d["final"][c]["rng"]
    assert [a["step"] for a in d["checks"]] == [12, 384, 756, 1128, 1500]
    assert len(d["rows"]) == 48
    for g in range(4):
        rows = d["rows"][12 * g : 12 * g + 12]
        assert all(r["group"] == g for r in rows)
        assert [r["key"] for r in rows] == order(keys, g, d["reverse"])
    for k in keys:
        history = np.array(d["history"][k])
        assert history.shape == (1500, 3) and np.isfinite(history).all()
        assert (history[:, 0] > 0).all() and (history[:, 2] > 0).all()
        assert ((0 <= history[:, 1]) & (history[:, 1] <= 1)).all()
        scores = [v["scores"][k] for v in d["checks"]] + [
            d["final"][k][e] for e in ("native", "common")
        ]
        assert all(isfinite(l) and l > 0 and 0 <= a <= 1 for l, a in scores)
        assert d["counts"][k] == {
            "changed": 12 if k == c else 0,
            "round": {}
            if k == "mx"
            else {"situ": 6, "projections": 12, "bytes": 125841408},
            "span": dict.fromkeys(("dy", "gate", "x", "z"), 54) if k == c else {},
        }
        rows = [r for r in d["rows"] if r["key"] == k]
        assert [r["step"] for r in rows] == list(range(105, 1501, 93))
        for r in rows:
            assert len(r["phase_ms"]) == 3
            assert all(
                isfinite(x) and x > 0
                for x in (r["wall_ms"], r["gpu_ms"], *r["phase_ms"])
            )
    for left, right in (("mx", c), ("mx", "s16"), ("s16", c)):
        p = d["pairs"][left + "_to_" + right]
        assert p["groups"] == ratios(d, left, right, "wall_ms")
        assert p["speed"] == ratio(p["groups"])


def ratios(d, left, right, field):
    def center(k, g):
        return median(r[field] for r in d["rows"] if r["group"] == g and r["key"] == k)

    return [center(left, g) / center(right, g) for g in range(4)]


def early(root, opt, seed, reference):
    key = f"{opt}{seed}.json"
    d = json.loads((root / ("early_" + key)).read_bytes())
    assert d["archive"] == sha256((root / key).read_bytes()).hexdigest()
    assert (d["seed"], d["opt"], d["cut"], d["steps"]) == (seed, opt, 12, 1500)
    assert (
        d["source"]["masked_situ_transfer.py"]
        == reference["source"]["masked_situ_transfer.py"]
    )
    assert d["history"][:12] == reference["history"]["mx"][:12]
    assert d["rng"] == reference["final"]["s16"]["rng"]
    metrics = np.array(d["history"])
    assert metrics.shape == (1500, 3) and np.isfinite(metrics).all()
    assert (metrics[:, 0] > 0).all() and (metrics[:, 2] > 0).all()
    assert ((0 <= metrics[:, 1]) & (metrics[:, 1] <= 1)).all()
    assert [s for s, _ in d["checks"]] == [384, 756, 1128, 1500]
    assert all(isfinite(l) and l > 0 and 0 <= a <= 1 for _, (l, a) in d["checks"])
    row = {"optimizer": opt, "seed": seed}
    for field in ("native", "common"):
        loss, acc = d[field]
        assert 0 < loss and isfinite(loss) and 0 <= acc <= 1
        row[field + "_loss"] = loss
        row[field + "_accuracy"] = 100 * acc
        for name in ("s16", "mx"):
            l, a = reference["final"][name][field]
            row[field + "_loss_vs_" + name] = loss - l
            row[field + "_accuracy_vs_" + name] = 100 * (acc - a)
    for step, v in d["checks"]:
        row[f"loss_{step}"] = v[0]
    return row


def trajectory(runs):
    """Average matched 50-step loss differences before pooling seeds."""
    for opt, c in LOCKED.items():
        for start in range(0, 1500, 50):
            block = [runs[opt, seed]["history"] for seed in SEEDS]
            losses = {
                k: [mean(r[0] for r in h[k][start : start + 50]) for h in block]
                for k in ("mx", "s16", c)
            }
            gaps = [a - b for a, b in zip(losses["s16"], losses["mx"], strict=True)]
            yield {
                "optimizer": opt,
                "first": start + 1,
                "last": start + 50,
                "mx_loss": mean(losses["mx"]),
                "nv_loss": mean(losses["s16"]),
                "candidate_loss": mean(losses[c]),
                "nv_minus_mx": mean(gaps),
                "paired_sd": stdev(gaps),
                "nv_wins": sum(v < 0 for v in gaps),
            }


def report(root=ROOT, out=ROOT):
    runs = {}
    seeds, groups, curves, summary = [], [], [], []
    for opt, c in LOCKED.items():
        for seed in SEEDS:
            d = json.loads((root / f"{opt}{seed}.json").read_bytes())
            check(d, opt, seed)
            runs[opt, seed] = d
            for k in ("mx", "s16", c):
                key = {"optimizer": opt, "seed": seed, "arm": k}
                rows = [r for r in d["rows"] if r["key"] == k]
                norms = np.array(d["history"][k])[:, 2]
                record = {
                    **key,
                    "norm_p50": median(norms),
                    "norm_max": max(norms),
                    "clipped": int((norms > 1).sum()),
                    "setup_peak_mib": d["setup"][k]["peak"] / 2**20,
                }
                for read in ("native", "common"):
                    l, a = d["final"][k][read]
                    record.update({read + "_loss": l, read + "_accuracy": 100 * a})
                for a in d["checks"]:
                    loss, acc = a["scores"][k]
                    curves.append(
                        {**key, "step": a["step"], "loss": loss, "accuracy": 100 * acc}
                    )
                for field in ("wall_ms", "gpu_ms"):
                    record.update(distribution([r[field] for r in rows], field))
                    record[field + "_vs_mx"] = ratio(ratios(d, "mx", k, field))
                for g, (wall, gpu) in enumerate(
                    zip(
                        ratios(d, "mx", k, "wall_ms"),
                        ratios(d, "mx", k, "gpu_ms"),
                        strict=True,
                    )
                ):
                    groups.append(
                        {**key, "group": g, "wall_speed": wall, "gpu_speed": gpu}
                    )
                seeds.append(record)
        for arm in ("s16", c):
            block = [r for r in seeds if r["optimizer"] == opt and r["arm"] == arm]
            rates = [r for r in groups if r["optimizer"] == opt and r["arm"] == arm]
            s = {
                "optimizer": opt,
                "arm": arm,
                "wall_vs_mx": ratio([r["wall_speed"] for r in rates]),
                "min_wall": min(r["wall_speed"] for r in rates),
                "min_gpu": min(r["gpu_speed"] for r in rates),
                "passing": sum(
                    min(r["wall_speed"], r["gpu_speed"]) >= 1.25 for r in rates
                ),
            }
            for col in (
                "native_loss",
                "native_accuracy",
                "common_loss",
                "common_accuracy",
            ):
                s[col] = mean(r[col] for r in block)
                for base in ("mx", "s16"):
                    delta = [
                        r[col]
                        - next(
                            b[col]
                            for b in seeds
                            if b["optimizer"] == opt
                            and b["arm"] == base
                            and b["seed"] == r["seed"]
                        )
                        for r in block
                    ]
                    s[col + "_vs_" + base] = mean(delta)
                    if col.endswith("loss"):
                        s[col + "_sd_vs_" + base] = stdev(delta)
                        s[col + "_wins_vs_" + base] = sum(x < 0 for x in delta)
            summary.append(s)
    for k in ("extra", "validation", "source", "plans", "torch"):
        assert all(d[k] == runs["adamw", 751][k] for d in runs.values())
    for seed in SEEDS:
        for key in ("data", "init", "task"):
            assert runs["adamw", seed][key] == runs["muon", seed][key]
    for key in ("init", "data"):
        assert len({d[key] for d in runs.values()}) == len(SEEDS)
    assert len({d["device"] for d in runs.values()}) == 2
    for opt in LOCKED:
        assert len({runs[opt, s]["device"] for s in SEEDS}) == 1
    write(out / "training.csv", list(trajectory(runs)))
    write(
        out / "early.csv",
        [early(root, opt, seed, ref) for (opt, seed), ref in runs.items()],
    )
    for name, records in (
        ("seeds", seeds),
        ("summary", summary),
        ("groups", groups),
        ("curves", curves),
    ):
        write(out / (name + ".csv"), records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    p = parser.parse_args()
    report(p.root, p.root)
