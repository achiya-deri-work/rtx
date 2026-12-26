"""Check fixed-size and smaller routed updates and compare like-for-like gaps."""

import argparse
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_muon_exact as reference
from . import train_situ_muon_relative as study
from .report_nvfp4_tail import write

cross, load = reference.cross, reference.load
exact, adam = study.exact, study.adam
CONTRASTS = (
    ("relative", "exact"),
    ("down", "reduced"),
    ("down", "exact"),
    ("reduced", "exact"),
    ("down", "relative"),
)


def setup(tokens, meta):
    idx = 5 if tokens == 4096 else 0
    base = exact.parent.ROOT / str(tokens)
    prior = load(base / "setup.json")
    list(cross.parent.validate(load(base / "cold.json"), prior, tokens))
    folder = exact.ROOT / str(tokens)
    control = load(folder / "setup.json")
    reference.setup(control, prior, load(base / "731.json"), tokens)
    assert same_sources(
        meta["sources"],
        study.sources(idx),
        "2f3da5b8c3ba007e2ca5dd0481b1439a9a322e856ae4ef7580afe12c23296726",
        "d05d85ae1db42da1c36fcb8552935457f81b26dd311bf5871d3939c7d018093e",
    )
    assert meta["factors"] == {k: list(v) for k, v in study.FACTORS.items()}
    for k in ("device", "tokens", "plans", "torch"):
        assert meta[k] == control[k]
    init = load(folder / "731.json")
    for k in exact.MODES:
        a = init[k]
        assert meta[k] == dict(a, history=a["history"][:100], records=a["records"][:1])


def probes(rows, rule):
    factors = study.FACTORS[rule]
    expected = set(
        product(exact.study.STEPS, range(adam.DEPTH), ("gate", "up", "down"))
    )
    for step, layer, name, values in rows:
        ident = step, layer, name
        assert ident in expected
        expected.remove(ident)
        assert len(values) == 32
        target = factors[name == "down"] * exact.LR * 0.2
        for w, g, d, net, rel in values:
            assert all(isfinite(v) and v > 0 for v in (w, g, d, net, rel))
            assert abs(d - target) < 1e-9 and isclose(rel, d / w, rel_tol=1e-6)
            assert abs(net - d) <= (exact.LR * 0.1 + 1e-7) * w
        yield {
            "step": step,
            "layer": layer,
            "projection": name,
            "target": target,
            "max_error": max(abs(v[2] - target) for v in values),
            "weight": mean(v[0] for v in values),
            "gradient": mean(v[1] for v in values),
            "step_rms": mean(v[2] for v in values),
            "relative_pct": 100 * mean(v[4] for v in values),
        }
    assert not expected


def trial(tokens, seed, rule, d, ref):
    assert d["seed"] == ref["seed"] == seed and d["rule"] == rule
    assert d["hashes"] == ref["hashes"]
    for k, label in zip(exact.MODES, ("nv", "mx"), strict=True):
        a, b = d[k], ref[k]
        cross.check_history(a)
        for field in ("init", "parameters"):
            assert a[field] == b[field]
        assert a["history"][0] == b["history"][0]
        for x, y in zip(a["records"], b["records"], strict=True):
            assert x["rng"] == y["rng"] and x["state"] != y["state"]
        yield from cross.measurements(tokens, seed, label + "_" + rule, a)


def summarize(rows):
    index = {(r["tokens"], r["view"], r["seed"], r["path"], r["step"]): r for r in rows}
    assert len(index) == len(rows) == 960
    for t, view, metric, start in product(
        cross.audit.POOLS, ("native", "common"), ("loss", "accuracy_pct"), (800, 1000)
    ):
        data = {}
        for rule in study.FACTORS:
            for label in ("nv", "mx"):
                data[rule, label] = [
                    mean(
                        index[t, view, seed, label + "_" + rule, s][metric]
                        for s in range(start, 1001, 100)
                    )
                    for seed in adam.SEEDS
                ]
            data[rule, "gap"] = [
                x - y for x, y in zip(data[rule, "nv"], data[rule, "mx"], strict=True)
            ]
        for rule, base in [*((k, "") for k in study.FACTORS), *CONTRASTS]:
            for key in ("nv", "mx", "gap"):
                v = data[rule, key]
                if base:
                    v = [x - y for x, y in zip(v, data[base, key], strict=True)]
                sign = -1 if metric == "loss" else 1
                yield dict(
                    tokens=t,
                    view=view,
                    metric=metric,
                    start=start,
                    rule=rule,
                    minus=base,
                    key=key,
                    mean=mean(v),
                    sd=stdev(v),
                    favorable=sum(sign * x > 0 for x in v) if base else "",
                    **{f"s{s}": x for s, x in zip(adam.SEEDS, v, strict=True)},
                )


def clipping(tokens, rule, d):
    """Report distinct clip decisions for AdamW and for each routed block."""
    for key in exact.MODES:
        history = d[key]["history"]
        for start, stop in ((0, 100), (100, adam.STEPS)):
            norms = history[start:stop]
            for i in range(adam.DEPTH + 1):
                values = [r[2 + i] for r in norms]
                yield {
                    "tokens": tokens,
                    "seed": d["seed"],
                    "mode": key,
                    "rule": rule,
                    "first_step": start + 1,
                    "last_step": stop,
                    "group": f"routed_{i - 1}" if i else "adamw",
                    "norm_mean": mean(values),
                    "norm_max": max(values),
                    "clipped": sum(v + 1e-6 > 1 for v in values),
                    "steps": len(norms),
                }


def report(root, verify_data=False):
    rows, measured, clipping_rows = [], [], []
    for t in cross.audit.POOLS:
        src = root / str(t)
        setup(t, load(src / "setup.json"))
        for seed in adam.SEEDS:
            name = f"{seed}.json"
            ref = load(exact.ROOT / str(t) / name)
            orig = load(exact.parent.ROOT / str(t) / name)
            clipping_rows.extend(clipping(t, "exact", ref))
            rows.extend(
                r
                for r in reference.scores(t, seed, ref, orig, verify_data)
                if r["path"].endswith("_exact")
            )
            for rule in tuple(study.FACTORS)[1:]:
                d = load(src / f"{rule}_{name}")
                rows.extend(trial(t, seed, rule, d, ref))
                clipping_rows.extend(clipping(t, rule, d))
                for key in exact.MODES:
                    measured.extend(
                        dict(tokens=t, seed=seed, mode=key, rule=rule, **r)
                        for r in probes(d["probes"][key], rule)
                    )
    summary = list(summarize(rows))
    for name, values in (
        ("scores", rows),
        ("steps", measured),
        ("summary", summary),
        ("clipping", clipping_rows),
    ):
        write(root / (name + ".csv"), values)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=study.ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for r in report(args.root, args.verify_data):
        if r["start"] == 800 and r["view"] == "native" and r["metric"] == "loss":
            print(
                r["tokens"],
                r["rule"],
                r["minus"],
                r["key"],
                round(r["mean"], 6),
                r["favorable"],
            )
