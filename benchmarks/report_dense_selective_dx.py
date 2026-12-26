"""Audit dense transfer of selective NVFP4 dX packing, keeping replay seeds separate."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import report_e32_activation_dw as data
from . import report_projection_dy as prior

ROOT = prior.ROOT.parent / "selective_dx"
MODELS = ("D512", "D1024")
FRESH = (744, 745, 746)
KEYS = (*prior.KEYS, "dx")
OPTS = prior.OPTS
RANGES = ((1, 64), (65, 384), (385, 1250), (1251, 1500))


def reference(model, opt):
    path, source = prior.inputs(model, opt, 741, prior.ROOT)
    d = json.loads(path.read_bytes())
    prior.verify(d, model, opt, 741, json.loads(source.read_bytes()))
    return d, prior.digest(path)


def verify(d, model, opt, seed, ref, digest):
    assert (d["width"], d["opt"], d["seed"]) == (int(model[1:]), opt, seed)
    assert d["anchor"] == digest and d["plan"] == ref["plan"]
    assert d["reverse"] is bool((seed + OPTS.index(opt)) % 2)
    assert d["reused"] is (seed != 741)
    assert d["task"] == dict(ref["task"], mask_seed=8000 + seed)
    assert d["extra"] == ref["extra"] and d["window"] == data.window(
        d["extra"]["start"]
    )
    m = d["meta"]
    assert m == dict(ref["meta"], data=m["data"], init=m["init"])
    assert all(len(bytes.fromhex(m[f])) == 32 for f in ("data", "init"))
    assert set(d["sources"]) == (
        set(ref["sources"]) - {"train_dense_projection_dy.py"}
    ) | {
        "selective_dx.py",
        "train_dense_selective_dx.py",
        "experimental_direct_projection.py",
        "train_e32_activation_dw.py",
        "e32_masked.py",
        "compare_situ_published_model.py",
    }
    prior.verify_source(d["sources"])
    assert [r["step"] for r in d["checks"]] == list(prior.STEPS)
    for x in [d[f] for f in ("counts", "history", "earlier", "final", "setup")] + [
        r["scores"] for r in d["checks"]
    ]:
        assert set(x) == set(KEYS)
    depth = 6 if model == "D512" else 8
    for k in KEYS:
        compiled = ref["counts"]["nv" if k == "dx" else k].copy()
        compiled.pop("dy")
        sites = {}
        if k == "dy":
            sites = {"dy": 18 * depth}
        if k == "dx":
            sites = {
                "o": 9 * depth,
                "qkv": 9 * depth,
                "fresh" if depth == 6 else "prepared": 18 * depth,
            }
        assert d["counts"][k] == {"sites": sites, "compiled": compiled}
        assert d["final"][k]["rng"] == d["earlier"][k]["rng"]
        if seed == 741 and k in prior.KEYS:
            assert m == ref["meta"] and d["history"][k] == ref["history"][k]
            assert d["earlier"][k] == ref["final"][k]
            for x, y in zip(d["checks"], ref["checks"], strict=True):
                assert x["scores"][k] == y["scores"][k]
    for scores in (d["earlier"], d["final"]):
        assert scores["mx"]["native"] == scores["mx"]["common"]
        for k in KEYS:
            assert len(bytes.fromhex(scores[k]["rng"])) == 32
            for f in ("native", "common"):
                loss, acc = scores[k][f]
                assert 0 < loss < 100 and 0 <= acc <= 1
        assert len({scores[k]["rng"] for k in KEYS[1:]}) == 1
    assert len({tuple(d["history"][k][0][:2]) for k in KEYS[1:]}) == 1
    assert len({d["history"][k][0][2] for k in KEYS[1:]}) == 3
    prior.verify_measurements(d, model, seed, KEYS, reused=d["reused"])


def intervals(d, trial):
    tag = {k: trial[k] for k in ("model", "opt", "seed", "key")}
    for start, end in RANGES:
        cur = np.array(d["history"][trial["key"]][start - 1 : end])
        mx = np.array(d["history"]["mx"][start - 1 : end])
        x = cur[:, 2]
        yield dict(
            **tag,
            start=start,
            end=end,
            clip_rate=np.mean(x > 1),
            p50=np.median(x),
            p95=np.quantile(x, 0.95),
            p99=np.quantile(x, 0.99),
            maximum=x.max(),
            relative_median=np.median(x) / np.median(mx[:, 2]),
            train_gap=np.mean(cur[:, 0] - mx[:, 0]),
            train_acc_pp=100 * np.mean(cur[:, 1] - mx[:, 1]),
        )


def report(root=ROOT, corpus=None):
    seeds, groups, checks, norms = [], [], [], []
    initial, batches = {}, {}
    if corpus:
        data.corpus(corpus)
    for model in MODELS:
        for opt in OPTS:
            ref, digest = reference(model, opt)
            for seed in (741, *FRESH):
                d = json.loads(
                    (root / f"{model.lower()}_{opt}{seed}.json").read_bytes()
                )
                verify(d, model, opt, seed, ref, digest)
                m = d["meta"]
                if corpus and seed not in batches:
                    prior.e128.verify_data(corpus, dict(d, **m), 8192)
                    if seed == 741:
                        prior.validate_corpus(corpus, d, model)
                assert initial.setdefault((model, seed), m["init"]) == m["init"]
                assert batches.setdefault(seed, (m["data"], m["validation"])) == (
                    m["data"],
                    m["validation"],
                )
                trials, g, c = prior.measure(d, model, opt, seed, keys=KEYS)
                for r in trials:
                    k = r["key"]
                    if d["reused"]:
                        r["setup_peak_mib"] = r["resident_mib"] = None
                    r["earlier_delta"] = (
                        d["earlier"][k]["native"][0] - d["earlier"]["nv"]["native"][0]
                    )
                    r["earlier_common_delta"] = (
                        d["earlier"][k]["common"][0] - d["earlier"]["nv"]["common"][0]
                    )
                    r["vs_dy"] = r["loss"] - d["final"]["dy"]["native"][0]
                    norms.extend(intervals(d, r))
                seeds.extend(trials)
                groups.extend(g)
                checks.extend(c)
    assert len(set(initial.values())) == len(initial)
    assert len({v[0] for v in batches.values()}) == len(batches)
    assert len({v[1] for v in batches.values()}) == 1

    def tag(r):
        return r["model"], r["opt"], r["key"]

    # Only the initial graph capture provides allocation measurements.
    cold = {tag(r): r for r in seeds if r["seed"] == 741}
    fresh = [
        dict(r, **{f: cold[tag(r)][f] for f in ("setup_peak_mib", "resident_mib")})
        for r in seeds
        if r["seed"] in FRESH
    ]
    timed = [r for r in groups if r["seed"] in FRESH]
    summary = list(
        prior.summary(fresh, timed, models=MODELS, keys=KEYS, seed_ids=FRESH)
    )
    for row in summary:
        for f in ("earlier_delta", "earlier_common_delta", "vs_dy"):
            vals = [r[f] for r in fresh if tag(r) == tag(row)]
            row[f] = mean(vals)
            row[f + "_wins"] = sum(v < 0 for v in vals)
        for f in ("p50", "p99", "clip_rate"):
            row["end_" + f] = median(
                r[f]
                for r in norms
                if tag(r) == tag(row) and r["seed"] in FRESH and r["end"] == 1500
            )
    return {
        "summary": summary,
        "seeds": seeds,
        "groups": groups,
        "checks": checks,
        "norms": norms,
    }


def render(tables):
    template = Path(__file__).with_name("plot_dense_selective_dx.html").read_text()
    payload = {k: tables[k] for k in ("summary", "seeds", "norms", "checks")}
    return template.replace(
        "__DATA__", json.dumps(payload, allow_nan=False, separators=(",", ":"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    tables = report(args.root, args.corpus)
    for name, rows in tables.items():
        prior.write(args.root / f"{name}.csv", rows)
    (args.root / "index.html").write_text(render(tables))
