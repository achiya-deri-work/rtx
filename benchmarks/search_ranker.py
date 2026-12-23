"""Benchmark-only, CPU-trained trees. The exported JSON needs no sklearn runtime."""

import math
from collections import Counter, defaultdict
from statistics import mean, median

from rtx.autotune._opening_features import encoded, features, leaves, predict

from .search_learning import MLP, write

GAIN = 1.015


__all__ = ["encoded", "features", "fit", "leaves", "pairs", "predict", "protected_prefix"]


def fit(rows, probability):
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_selection import VarianceThreshold

    vec = DictVectorizer(dtype=np.float32)
    raw = vec.fit_transform([r["x"] for r in rows])
    select = VarianceThreshold(0)
    X = select.fit_transform(raw)
    names = vec.get_feature_names_out()[select.get_support()]
    y = np.array([r["y"] for r in rows])
    cls = GradientBoostingClassifier if probability else GradientBoostingRegressor
    booster = cls(
        n_estimators=72,
        max_depth=3,
        min_samples_leaf=14,
        learning_rate=0.08,
        max_features=0.7,
        random_state=639,
    ).fit(X, y)
    bias = math.log(y.mean() / (1 - y.mean())) if probability else float(y.mean())
    trees = []
    for estimator in booster.estimators_.ravel():
        t = estimator.tree_
        trees.append(
            [
                [
                    str(names[j]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                ]
                if j >= 0
                else [None, float(t.value[i, 0, 0] * booster.learning_rate), -1, -1]
                for i, j in enumerate(t.feature)
            ]
        )
    model = {"probability": probability, "bias": bias, "trees": trees}
    expected = booster.predict_proba(X)[:, 1] if probability else booster.predict(X)
    np.testing.assert_allclose(
        [predict(model, r["x"]) for r in rows], expected, rtol=1e-6, atol=1e-7
    )
    return model


def pairs(session):
    by_id = {}
    for r in session["rows"]:
        parent = by_id.get(r["parent"])
        if parent and parent["eligible"]:
            ok = bool(r["eligible"])
            gain = parent["median_ms"] / r["median_ms"] if ok else None
            yield {
                "session": session["session"],
                "family": session["family"],
                "device": session["device"],
                "fold": session["fold"],
                "eligible": ok,
                "gain": gain,
                "y": int(ok and gain >= GAIN),
                "x": encoded(
                    features(session["context"], r["config"], parent["config"])
                ),
            }
        by_id[r["config_id"]] = r


def probability_metrics(rows, prior):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = [r["y"] for r in rows]
    p = [r["p"] for r in rows]
    ranked = sorted(rows, key=lambda r: -r["p"])
    return {
        "n": len(y),
        "sessions": len({r["session"] for r in rows}),
        "wins": sum(y),
        "rate": mean(y),
        "ineligible": sum(not r["eligible"] for r in rows),
        "brier": mean((a - b) ** 2 for a, b in zip(y, p)),
        "family_baseline_brier": mean((r["y"] - prior[r["family"]]) ** 2 for r in rows),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
        "average_precision": float(average_precision_score(y, p)) if sum(y) else None,
        "top_quartile_rate": mean(r["y"] for r in ranked[: math.ceil(len(rows) / 4)]),
        "calibration": [
            {
                "n": len(bin_rows),
                "predicted": mean(r["p"] for r in bin_rows),
                "actual": mean(r["y"] for r in bin_rows),
            }
            for lo, hi in zip((0, 0.025, 0.05, 0.1, 0.2), (0.025, 0.05, 0.1, 0.2, 1.01))
            if (bin_rows := [r for r in rows if lo <= r["p"] < hi])
        ],
    }


def mutations(root, data):
    train = [r for s in data if s["fold"] == "train" for r in pairs(s)]
    valid = [r for s in data if s["fold"] == "validation" for r in pairs(s)]
    model = fit(train, True)
    prior = {
        k: mean(r["y"] for r in train if r["family"] == k)
        for k in {r["family"] for r in train}
    }
    for r in valid:
        r["p"] = predict(model, r["x"])
    report = {
        "threshold": GAIN,
        "train": len(train),
        "positives": sum(r["y"] for r in train),
        "base_rates": prior,
        "validation": probability_metrics(valid, prior),
    }
    for field in ("device", "family"):
        report[field] = {
            k: probability_metrics([r for r in valid if r[field] == k], prior)
            for k in sorted({r[field] for r in valid})
        }
    write(root / "mutation_model.json", model)
    write(root / "mutations.json", report)
    print(report["validation"])


def utility(session):
    valid = [r["median_ms"] for r in session["rows"] if r["eligible"]]
    best = min(valid, default=None)
    for r in session["rows"]:
        yield best / r["median_ms"] if r["eligible"] else 0.0


def rank_metrics(rows):
    """Outcome prediction and hindsight ordering of the same logged candidate set."""
    if not rows:
        return {}
    groups = defaultdict(list)
    for r in rows:
        groups[r["session"]].append(r)
    result = {
        "rows": len(rows),
        "ineligible": sum(not r["y"] for r in rows),
        "mae": mean(abs(r["p"] - r["y"]) for r in rows),
    }
    valid = [v for v in groups.values() if len(v) > 1 and max(r["y"] for r in v) > 0]
    result["comparable"] = len(valid)
    for k in (1, 3, 5):
        for name in ("current", "ranked"):
            top = [
                max(
                    r["y"]
                    for r in (
                        s if name == "current" else sorted(s, key=lambda r: -r["p"])
                    )[:k]
                )
                for s in valid
            ]
            if top:
                result[f"{name}_{k}"] = {
                    "mean_utility": mean(top),
                    "within_1pct": sum(v >= 1 / 1.01 for v in top),
                    "all_invalid": top.count(0),
                }
    return result


def rank(root, data):
    models = {}
    reports = {}
    for family in sorted({s["family"] for s in data}):
        rows = []
        counts = Counter()
        for s in data:
            if s["family"] != family or s["fold"] == "test":
                continue
            best = math.inf
            for r, y in zip(s["rows"], utility(s), strict=True):
                if s["fold"] == "train":
                    if not r["eligible"]:
                        counts["failed" if r["status"] != "ok" else "unreliable"] += 1
                    else:
                        if r["median_ms"] > best:
                            counts["slower_than_incumbent"] += 1
                        best = min(best, r["median_ms"])
                rows.append(
                    {
                        "session": s["session"],
                        "fold": s["fold"],
                        "y": y,
                        "x": encoded(features(s["context"], r["config"])),
                    }
                )
        train = [r for r in rows if r["fold"] == "train"]
        valid = [r for r in rows if r["fold"] == "validation"]
        model = fit(train, False)
        for r in valid:
            r["p"] = predict(model, r["x"])
        models[family] = model
        reports[family] = {
            "train": len(train),
            **counts,
            "validation": rank_metrics(valid),
        }
        print(family, reports[family])
    write(root / "rank.json", reports)
    write(root / "rank_model.json", models)


def dense_record(s):
    from rtx.autotune.mlp import active_schedule
    from rtx.mlp import MLP_CONFIG_REVISION, MXFP8MLPConfig

    w = s["context"]["workload"]
    state = w.get("backward_state", "recompute")
    group = "shared" if s["spec"]["experts"] else state
    rows = [r for r in s["rows"] if r["eligible"]]
    if not rows:
        return None
    best = min(rows, key=lambda r: r["median_ms"])

    def active(r):
        c = MXFP8MLPConfig.from_dict({"revision": MLP_CONFIG_REVISION, **r["config"]})
        return dict(leaves(active_schedule(c, w["precision"], w["phase"], state)))

    schedules = [active(r) for r in rows]
    active_best = schedules[rows.index(best)]
    prepared = [
        c
        for c in schedules
        if c.get("gate_backend") == c.get("down_backend") == "prequant"
    ]
    values = defaultdict(set)
    for c in prepared:
        for key, v in c.items():
            values[key].add(v)
    prefix = {}
    for n in (2, 4, 8, 16):
        early = [r for r in rows if r["seq"] < n]
        if early and len(s["rows"]) >= n:
            top = min(early, key=lambda r: r["median_ms"])
            prefix[str(n)] = top["median_ms"] / best["median_ms"]
    return {
        "model": s["model"],
        "device": s["device"],
        "effort": s["effort"],
        "group": group,
        "trials": len(s["rows"]),
        "best_trial": best["seq"] + 1,
        "strategy": best["strategy"],
        "best": best["config_id"],
        "prefix": prefix,
        "prepared": len(prepared),
        "varied": sorted(k for k, v in values.items() if len(v) > 1),
        "winner_pair": "/".join(
            str(active_best.get(k)) for k in ("gate_backend", "down_backend")
        ),
    }


def dense_summary(records):
    result = {
        "sessions": len(records),
        "unique_best": len({r["best"] for r in records}),
        "trials": dict(Counter(r["trials"] for r in records)),
        "best_trial": dict(Counter(r["best_trial"] for r in records)),
        "best_strategy": dict(Counter(r["strategy"] for r in records)),
        "best_backends": dict(Counter(r["winner_pair"] for r in records)),
        "varied_within_prepared": dict(
            Counter(k for r in records for k in r["varied"])
        ),
    }
    for n in ("2", "4", "8", "16"):
        factors = [r["prefix"][n] for r in records if n in r["prefix"]]
        if factors:
            result["after_" + n] = {
                "n": len(factors),
                "median_gain": median(factors),
                "max_gain": max(factors),
                "above_1p5": sum(x >= GAIN for x in factors),
                "above_5": sum(x >= 1.05 for x in factors),
            }
    return result


def dense(root, data):
    groups = defaultdict(list)
    for s in data:
        if s["family"] != MLP:
            continue
        r = dense_record(s)
        if r is None:
            continue
        groups[r["group"] + "/" + s["effort"]].append(r)
    report = {}
    for key, rows in sorted(groups.items()):
        summary = dense_summary(rows)
        report[key] = {
            "summary": summary,
            "sessions": [{k: v for k, v in r.items() if k != "varied"} for r in rows],
        }
        print(key, len(rows), summary["trials"], summary.get("after_4"))
    write(root / "dense.json", report)


def protected_prefix(probabilities):
    """Keep both geometric contrasts when the seed or either contrast is risky."""
    return (
        min(3, len(probabilities))
        if min(probabilities[:3], default=1.0) < 0.9
        else min(1, len(probabilities))
    )


def reliability(root, data):
    import json

    from .search_learning import ROUTE

    sessions = [s for s in data if s["family"] == ROUTE]

    def rows(s):
        return [
            {"x": encoded(features(s["context"], t["config"])), "y": int(t["eligible"])}
            for t in s["rows"]
        ]

    train = [r for s in sessions if s["fold"] == "train" for r in rows(s)]
    model = fit(train, True)
    ranker = json.loads((root / "rank_model.json").read_text())[ROUTE]
    report = {"train": len(train), "eligible": sum(r["y"] for r in train)}
    for fold in ("validation", "test"):
        results = defaultdict(list)
        ineligible = guarded = 0
        losses = []
        for s in sessions:
            if s["fold"] != fold:
                continue
            vals = rows(s)
            prob = [predict(model, r["x"]) for r in vals]
            losses.extend((r["y"] - p) ** 2 for r, p in zip(vals, prob, strict=True))
            outcomes = list(utility(s))
            if not max(outcomes):
                ineligible += 1
                continue
            predicted = [predict(ranker, r["x"]) for r in vals]
            guard = protected_prefix(prob)
            guarded += guard > 1
            for policy, n in (
                ("current", len(vals)),
                ("ranked", 0),
                ("mandatory", 1),
                ("guarded", guard),
            ):
                order = list(range(n)) + sorted(
                    range(n, len(vals)), key=lambda i: -predicted[i]
                )
                results[policy].append(max(outcomes[i] for i in order[:3]))
        report[fold] = {
            "no_eligible": ineligible,
            "protected": guarded,
            "brier": mean(losses),
            "top3": {
                k: {
                    "n": len(v),
                    "mean": mean(v),
                    "within_1pct": sum(x >= 1 / 1.01 for x in v),
                    "all_invalid": v.count(0),
                }
                for k, v in results.items()
            },
        }
    write(root / "reliability_model.json", model)
    write(root / "reliability.json", report)
