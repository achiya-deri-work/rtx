"""Validate E32 first-update replays and summarize seed-paired outcomes."""

import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_muon_exact as reference
from . import train_situ_muon_startup as study
from .report_nvfp4_tail import write

cross, load = reference.cross, reference.load
exact, adam = study.exact, study.adam
LABELS = {"selected": "nv", "mx": "mx"}
VIEWS = ("native", "common")
WINDOWS = {
    "1": (1,),
    "10": (10,),
    "100": (100,),
    "late": (800, 900, 1000),
    "1000": (1000,),
}


def setup(meta, tokens):
    assert same_sources(
        meta["sources"],
        study.sources(5 if tokens == 4096 else 0),
        "11274ecc8290c3227e413d635b3ccc9f1b50e8a584e4d86098d5c16f8b904f28",
        "6c6b71ade2d54e7a6cc3774ae7044d1727cd9cfa459b0862da50016a46289dd5",
    )
    base = exact.parent.ROOT / str(tokens)
    prior = load(base / "setup.json")
    list(cross.parent.validate(load(base / "cold.json"), prior, tokens))
    control = load(exact.ROOT / str(tokens) / "setup.json")
    reference.setup(control, prior, load(base / "731.json"), tokens)
    for name in ("torch", "device", "tokens", "plans"):
        assert meta[name] == control[name]


def checks(row):
    for rule in ("five", "startup"):
        data = row[rule]
        assert list(data["early"]) == list(map(str, study.EARLY))
        for metrics in data["early"].values():
            assert set(metrics) == set(VIEWS)
            for loss, acc in metrics.values():
                assert isfinite(loss) and loss > 0 and 0 <= acc <= 1
        assert len(data["checks"]) == adam.DEPTH
        assert len({pair[0]["before"] for pair in data["checks"]}) == adam.DEPTH
        for a, b in data["checks"]:
            assert a["after"] == b["before"]
            for i, r in enumerate((a, b), 1):
                assert r["step"] == i and r["iterations"] == (
                    3 if rule == "startup" and i == 1 else 5
                )
                for k in ("grads", "moment", "before", "after"):
                    cross.audit.digest(r[k])
                count, lo, hi = r["rms"]
                assert count == 96 and 6e-5 - 1e-9 < lo <= hi < 6e-5 + 1e-9
    for a, b in zip(row["five"]["checks"], row["startup"]["checks"], strict=True):
        assert all(a[0][k] == b[0][k] for k in ("grads", "moment", "before"))
        assert a[0]["after"] != b[0]["after"]


def scores(d, ref, tokens, seed, key):
    assert d["seed"] == ref["seed"] == seed and d["mode"] == key
    assert d["hashes"] == ref["hashes"]
    a, b = ref[key], d["trial"]
    assert d["control"] == dict(a, history=a["history"][:100], records=a["records"][:1])
    cross.check_history(b)
    assert b["init"] == a["init"] and b["parameters"] == a["parameters"]
    assert b["history"][0] == a["history"][0] and b["history"][1] != a["history"][1]
    for r, s in zip(a["records"], b["records"], strict=True):
        assert r["rng"] == s["rng"] and r["state"] != s["state"]
    checks(d)
    for rule, results in (("five", a), ("startup", b)):
        early = [{"step": int(step), **v} for step, v in d[rule]["early"].items()]
        yield from cross.measurements(
            tokens,
            seed,
            LABELS[key] + "_" + rule,
            {"records": early + results["records"]},
        )


def effects(rows):
    idx = {(r["tokens"], r["seed"], r["path"], r["view"], r["step"]): r for r in rows}
    assert len(idx) == len(rows) == 576
    for t, view, metric, window in product(
        cross.audit.POOLS, VIEWS, ("loss", "accuracy_pct"), WINDOWS
    ):
        points = []
        for seed in adam.SEEDS:

            def avg(path, t=t, view=view, metric=metric, seed=seed, window=window):
                return mean(
                    idx[t, seed, path, view, s][metric] for s in WINDOWS[window]
                )

            nv, mx = avg("nv_five"), avg("mx_five")
            n, m = avg("nv_startup"), avg("mx_startup")
            points.append(
                {
                    "nv_five": nv,
                    "mx_five": mx,
                    "nv_startup": n,
                    "mx_startup": m,
                    "nv_change": n - nv,
                    "mx_change": m - mx,
                    "five_gap": nv - mx,
                    "startup_gap": n - m,
                    "gap_change": (n - m) - (nv - mx),
                }
            )
        for key in points[0]:
            values = [p[key] for p in points]
            sign = 1 if metric == "accuracy_pct" else -1
            yield {
                "tokens": t,
                "view": view,
                "metric": metric,
                "window": window,
                "effect": key,
                "mean": mean(values),
                "sd": stdev(values),
                "favorable": sum(sign * x > 0 for x in values)
                if key.endswith("change")
                else "",
                **{f"s{s}": v for s, v in zip(adam.SEEDS, values, strict=True)},
            }


def training_windows(t, seed, key, d, ref):
    """The first training prediction precedes the changed update."""
    baseline = ref[key]["history"]
    trial = d["trial"]["history"]
    for first, last in ((2, 2), (3, 10), (11, 100), (101, 500), (501, 1000)):
        pair = list(
            zip(baseline[first - 1 : last], trial[first - 1 : last], strict=True)
        )
        assert len(pair) == last - first + 1
        yield {
            "tokens": t,
            "seed": seed,
            "precision": LABELS[key],
            "first": first,
            "last": last,
            "loss_change": mean(b[0] - a[0] for a, b in pair),
            "accuracy_change_pp": 100 * mean(b[1] - a[1] for a, b in pair),
            "adamw_preclip_norm_change": mean(b[2] - a[2] for a, b in pair),
            "expert_preclip_norm_change": mean(
                mean(b[3:]) - mean(a[3:]) for a, b in pair
            ),
        }


def report(root, verify_data=False):
    rows = []
    updates = []
    training = []
    for t in cross.audit.POOLS:
        path = root / str(t)
        setup(load(path / "setup.json"), t)
        for seed in adam.SEEDS:
            name = f"{seed}.json"
            ref = load(exact.ROOT / str(t) / name)
            orig = load(exact.parent.ROOT / str(t) / name)
            list(reference.scores(t, seed, ref, orig, verify_data))
            for key, precision in LABELS.items():
                d = load(path / f"{key}_{name}")
                rows.extend(scores(d, ref, t, seed, key))
                training.extend(training_windows(t, seed, key, d, ref))
                for rule in ("five", "startup"):
                    for layer, pair in enumerate(d[rule]["checks"]):
                        for r in pair:
                            count, lo, hi = r["rms"]
                            updates.append(
                                {
                                    "tokens": t,
                                    "seed": seed,
                                    "precision": precision,
                                    "rule": rule,
                                    "layer": layer,
                                    "step": r["step"],
                                    "iterations": r["iterations"],
                                    "count": count,
                                    "minimum": lo,
                                    "maximum": hi,
                                }
                            )
    summary = list(effects(rows))
    for k, values in (
        ("scores", rows),
        ("summary", summary),
        ("updates", updates),
        ("training", training),
    ):
        write(root / (k + ".csv"), values)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=study.ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for r in report(args.root, args.verify_data):
        if (
            r["view"] == "native"
            and r["metric"] == "loss"
            and r["effect"].endswith("change")
        ):
            print(
                r["tokens"],
                r["window"],
                r["effect"],
                *[round(r[k], 6) for k in ("mean", "sd", "s731", "s732", "s733")],
            )
