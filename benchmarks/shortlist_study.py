"""Fit offline, freeze every order before measuring held-out shapes, then score."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from rtx import _portable_predictor as portable
from .shortlist_pool import SEED, digest, panel, pool

POLICIES = ("structural", "retrieval", "tree", "mlp", "quantile")
BUILDS = (2, 4, 8)
WALL = (1., 2.)
MARGIN = .02


def features(family, shape, candidate):
    m, n, k = shape
    cfg = candidate["config"]
    f = dict(m=m, n=n, k=k, work=m*n*k)
    if family == "qk":
        rows, heads, warps = cfg["rows"], cfg["head_tile"], cfg["warps"]
        blocks = math.ceil(m / rows) * math.ceil(n / heads)
        f.update(tile=rows*heads, elements_per_lane=rows*heads*k/(warps*32),
                 partial_bytes=math.ceil(m/rows)*n*k*4, head_waste=math.ceil(n/heads)*heads/n)
    else:
        cfg = cfg["gemm"]
        a, b = cfg["tile_m"], cfg["tile_n"]
        blocks = math.ceil(m/a)*math.ceil(n/b)
        warps = cfg["atom_layout_m"]*cfg["atom_layout_n"]
        f.update(tile=a*b, elements_per_lane=a*b/(warps*32),
                 tile_bytes=(a+b)*cfg["tile_k"]*cfg["stages"],
                 tile_waste=blocks*a*b/(m*n), reuse=a*b/(a+b), intensity=m*n*k/(m*k+n*k+2*m*n))
    f.update(blocks=blocks, warps_total=blocks*warps)
    for slots in (170, 340, 680):
        f[f"wave_{slots}"] = blocks / (math.ceil(blocks/slots)*slots)
    x = {"derived." + key: v for key, v in f.items()}
    for key, value in cfg.items():
        if isinstance(value, (float, int)):
            x["config." + key] = value
        else:
            x[f"config.{key}={value}"] = 1.
    return dict(family=family, revision=1, features=x)


def observations(folder, pools, split):
    records = []
    for i, frozen in enumerate(pools[split]):
        data = json.loads((folder / f"{split}-{i:02d}.json").read_text())
        if data["pool"] != digest(frozen) or len(data["rows"]) != len(frozen["candidates"]):
            raise ValueError("pool or measurement count changed")
        for r in data["rows"]:
            if (r["build"]["hit"] or not math.isfinite(r["seconds"]) or r["seconds"] <= 0
                    or not math.isfinite(r["max_abs"]) or r["peak_bytes"] < 0
                    or any(not math.isfinite(r[k]["ms"]) or r[k]["ms"] <= 0
                           or statistics.median(r[k]["samples"]) != r[k]["ms"]
                           for k in ("first", "second"))):
                raise ValueError("invalid measurement")
        records.append(data)
    if any(d["env"] != records[0]["env"] for d in records):
        raise ValueError("mixed execution environments")
    return records


def fit(family, pools, records):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor

    rows, ratios, good, nearest = [], [], [], []
    for spec, record in zip(pools["train"], records, strict=True):
        vals = [statistics.geometric_mean([r["first"]["ms"], r["second"]["ms"]])
                for r in record["rows"]]
        valid = [i for i, r in enumerate(record["rows"])
                 if r["first"]["stationary"] and r["second"]["stationary"]]
        if 0 not in valid or len(valid) < 8:
            continue
        order = sorted(valid, key=vals.__getitem__)
        nearest.append([spec["shape"], [spec["candidates"][i]["id"] for i in order]])
        for i in valid:
            rows.append(features(family, spec["shape"], spec["candidates"][i]))
            ratios.append(math.log(vals[i]/vals[0]))
            good.append(i in order[:math.ceil(len(order)/4)])
    if not nearest:
        raise ValueError("no stable training shapes")
    views = [portable.feature_view(r) for r in rows]
    names = sorted(set().union(*(v.keys() for v in views)))
    x = np.array([[v.get(n, 0) for n in names] for v in views], dtype=np.float32)
    keep = np.ptp(x, axis=0) > 0
    names = [n for n, selected in zip(names, keep) if selected]
    x = x[:, keep]
    mean, scale = x.mean(0), x.std(0)
    norm = (x - mean) / scale
    net = MLPRegressor(hidden_layer_sizes=(32, 16), solver="lbfgs", max_iter=600,
                       alpha=.1, random_state=SEED).fit(norm, ratios)
    models = dict(structural={}, retrieval=nearest)
    for name in ("mlp", "tree", "quantile"):
        head = "mlp" if name == "mlp" else "trees"
        if head == "mlp":
            params = dict(mean=mean.tolist(), scale=scale.tolist(),
                          layers=[dict(weight=w.tolist(), bias=b.tolist())
                                  for w, b in zip(net.coefs_, net.intercepts_)])
            expected = net.predict(norm)
        else:
            classifier = name == "quantile"
            cls = ExtraTreesClassifier if classifier else ExtraTreesRegressor
            est = cls(n_estimators=24, max_depth=6, min_samples_leaf=3, random_state=SEED,
                      n_jobs=1).fit(x, good if classifier else ratios)
            trees = []
            for tree in est.estimators_:
                t = tree.tree_
                y = t.value[:, 0, :]
                score = -y[:, 1] / y.sum(1) if classifier else y[:, 0]
                trees.append(np.column_stack((score / len(est.estimators_), t.feature,
                    t.threshold, t.children_left, t.children_right, t.children_left < 0,
                    np.zeros(t.node_count))).tolist())
            params = dict(trees=trees, baseline=0.)
            expected = -est.predict_proba(x)[:, 1] if classifier else est.predict(x)
        doc = dict(schema=portable.SCHEMA, feature_revision=portable.FEATURE_REVISION,
                   feature_names=names, models={head: {family: params}})
        scores = portable.PortablePredictor(doc, research=True).predict(rows, head)
        np.testing.assert_allclose(scores, expected, atol=2e-5)
        models[name] = doc
    return models


def rank(name, model, family, spec):
    items, shape = spec["candidates"], spec["shape"]
    order = list(range(len(items)))
    if name == "structural":
        return order
    if name == "retrieval":
        # Match active schedule IDs across shapes. Never transfer a timing.
        def distance(entry):
            return sum(abs(math.log2(a/b)) for a, b in zip(entry[0], shape))
        lookup = {c["id"]: i for i, c in enumerate(items)}
        preferred = [lookup[k] for _, ids in sorted(model, key=distance) for k in ids if k in lookup]
    else:
        rows = [features(family, shape, c) for c in items]
        head = "mlp" if name == "mlp" else "trees"
        scores = portable.PortablePredictor(model, research=True).predict(rows, head)
        preferred = sorted(order, key=scores.__getitem__)
    return list(dict.fromkeys([0, 1, *preferred, *order]))


def freeze(folder, family):
    manifest = json.loads((folder / "pools.json").read_text())
    if (folder / "orders.json").exists() or list(folder.glob("test-*.json")):
        raise FileExistsError("ranking must precede holdout collection")
    if {s["shape"][1] for s in manifest["test"]} & {s["shape"][1] for s in manifest["train"]}:
        raise ValueError("held-out head counts or widths overlap training")
    records = observations(folder, manifest, "train")
    models = fit(family, manifest, records)
    result = dict(pools=digest(manifest), train=digest(records), env=records[0]["env"],
                  builds=BUILDS, wall=WALL, margin=MARGIN, policies={})
    for name, model in models.items():
        path = folder / f"{name}.json"
        panel.write(path, model)
        choices = []
        for spec in manifest["test"]:
            start = time.perf_counter()
            proposal = pool(family, tuple(spec["shape"]))
            order = rank(name, json.loads(path.read_text()), family, proposal)
            seconds = time.perf_counter() - start
            if digest(proposal) != digest(spec):
                raise ValueError("non-deterministic pool")
            choices.append(dict(order=order, seconds=seconds))
        result["policies"][name] = dict(model=digest(model), bytes=path.stat().st_size,
                                         choices=choices)
        print(name, path.stat().st_size, statistics.median(r["seconds"] for r in choices))
    panel.write(folder / "orders.json", result)


def replay(rows, choice, *, builds=None, seconds=None):
    """Replay completed prefixes. Only the first pass determines incumbency."""
    order = choice["order"]
    if sorted(order) != list(range(len(rows))) or order[:2] != [0, 1]:
        raise ValueError("invalid order or unprotected opening")
    elapsed = choice["seconds"]
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid ranking cost")
    eligible = [i for i, r in enumerate(rows) if r["first"]["stationary"]]
    stable = {i: rows[i]["second"]["ms"] for i in eligible if rows[i]["second"]["stationary"]}
    if not stable:
        raise ValueError("no stable reference")
    best = min(stable.values())
    selected = hit = None
    peak = used = 0
    opportunity = None
    for i in order:
        r = rows[i]
        if used == builds or (seconds is not None and elapsed + r["seconds"] > seconds):
            break
        used += 1
        elapsed += r["seconds"]
        peak = max(peak, r["peak_bytes"])
        if i in stable:
            opportunity = min(opportunity or math.inf, stable[i])
        if i in eligible and (selected is None or r["first"]["ms"] < rows[selected]["first"]["ms"]):
            selected = i
        if hit is None and stable.get(selected, math.inf) <= best * (1 + MARGIN):
            hit = elapsed
    ms = stable.get(selected)
    return dict(selected=selected, ms=ms, best_ms=best, builds=used, peak_bytes=peak,
                seconds=elapsed, first_within_s=hit,
                regret_pct=None if ms is None else 100 * (ms / best - 1),
                opportunity_pct=None if opportunity is None else 100 * (opportunity / best - 1))


def summarize(results):
    valid = [r for r in results if r["ms"] is not None]
    regret = [r["regret_pct"] for r in valid]
    hits = [r["first_within_s"] for r in results if r["first_within_s"] is not None]
    return dict(n=len(results), missing=len(results)-len(valid),
                mean=statistics.mean(regret) if valid else None,
                p95=float(np.quantile(regret, .95)) if valid else None,
                worst=max(regret, default=None),
                within=sum(v <= 100*MARGIN for v in regret),
                opportunity=statistics.mean(r["opportunity_pct"] for r in valid) if valid else None,
                first_hits=len(hits), median_hit_s=statistics.median(hits) if hits else None,
                median_s=statistics.median(r["seconds"] for r in results),
                p95_s=float(np.quantile([r["seconds"] for r in results], .95)),
                mean_builds=statistics.mean(r["builds"] for r in results),
                peak_bytes=max(r["peak_bytes"] for r in results))


def score(folder, family):
    manifest, lock = [json.loads((folder / f"{k}.json").read_text()) for k in ("pools", "orders")]
    train = observations(folder, manifest, "train")
    test = observations(folder, manifest, "test")
    if (lock["pools"] != digest(manifest) or lock["train"] != digest(train)
            or lock["env"] != train[0]["env"] or lock["env"] != test[0]["env"]
            or tuple(lock["builds"]) != BUILDS or tuple(lock["wall"]) != WALL
            or lock["margin"] != MARGIN or set(lock["policies"]) != set(POLICIES)):
        raise ValueError("incompatible study or mixed environments")
    report = dict(family=family, orders=digest(lock), test=digest(test), env=lock["env"],
                  policies={}, counts={})
    for split, records in (("train", train), ("test", test)):
        rows = [r for d in records for r in d["rows"]]
        report["counts"][split] = dict(shapes=len(records), builds=len(rows),
            unique_build_ids=len({r["build"]["identity"] for r in rows}),
            unstable=sum(not r[p]["stationary"] for r in rows for p in ("first", "second")),
            retries=sum(r[p]["retries"] for r in rows for p in ("first", "second")))
    budgets = {f"b{b}": dict(builds=b) for b in BUILDS}
    budgets.update({f"s{int(s)}": dict(seconds=s) for s in WALL})
    for name in POLICIES:
        policy = lock["policies"][name]
        choices = policy["choices"]
        model = json.loads((folder / f"{name}.json").read_text())
        if policy["model"] != digest(model) or any(
                c["order"] != rank(name, model, family, spec)
                for c, spec in zip(choices, manifest["test"], strict=True)):
            raise ValueError("ranker or frozen order changed")
        data = report["policies"][name] = dict(bytes=policy["bytes"],
            host_ms=statistics.median(c["seconds"] for c in choices)*1000, budgets={})
        for key, budget in budgets.items():
            runs = [replay(d["rows"], c, **budget) for d, c in zip(test, choices, strict=True)]
            stats = summarize(runs)
            data["budgets"][key] = dict(stats=stats, runs=runs)
            print(name, key, *(round(stats[k], 3) if stats[k] is not None else "-" for k in
                  ("mean", "p95", "worst", "within", "missing", "median_s", "mean_builds")))
    panel.write(folder / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("family", choices=("gemm", "qk"))
    parser.add_argument("phase", choices=("freeze", "score"))
    args = parser.parse_args()
    (freeze if args.phase == "freeze" else score)(args.root / args.family, args.family)


if __name__ == "__main__":
    main()
