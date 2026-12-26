"""Audit the paired E32 sequence correction, held-out losses and matched gradient replays."""

import argparse
import json
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import report_e32_selective_dy as prior
from . import report_masked_e32_gradients as grad
from .report_e32_masked import OPTS, SEEDS, write

audit = prior.audit
ROOT = prior.ROOT.parent / "out_mean"
KEYS = ("mx", "nv", "qko_dx", "mean", "pair_mean")
EXTRA = {"train_e32_out_mean.py", "trace_out_mean.py"}
TRACE = {
    "trace_e32_out_mean.py",
    "trace_masked_e32_gradients.py",
    "masked_e32_gradients.py",
}


def verify(d, opt, seed):
    path = prior.ROOT / f"{opt}{seed}.json"
    old = json.loads(path.read_bytes())
    prior.verify(old, opt, seed)
    assert d["controls"] == audit.digest(path)
    assert all(d[k] == old[k] for k in ("meta", "reverse", "plan", "extra"))
    assert set(d["source"]) == set(old["source"]) | EXTRA
    audit.verify_source(d["source"])
    assert len(d["rows"]) == 16 * len(KEYS)
    assert set(d["pairs"]) == {f"{x}_to_{y}" for x, y in combinations(KEYS, 2)}
    audit.verify_measurements(d, "E32", seed, KEYS)
    for name in ("counts", "history", "setup", "final"):
        assert set(d[name]) == set(KEYS)
    for k in KEYS[:3]:
        for field in ("history", "counts", "final"):
            assert d[field][k] == old[field][k]
    for k in KEYS[1:]:
        assert d["history"][k][0][:2] == d["history"]["nv"][0][:2]
        assert d["final"][k]["rng"] == d["final"]["nv"]["rng"]
        assert d["counts"][k] == d["counts"]["nv"]
    assert len({d["history"][k][0][2] for k in KEYS[1:]}) == 4
    for check, control in zip(d["checks"], old["checks"], strict=True):
        assert check["step"] == control["step"] and set(check["scores"]) == set(KEYS)
        for k in KEYS[:3]:
            assert check["scores"][k] == control["scores"][k]


def pairs(seeds, groups):
    for opt in OPTS:
        values = {(r["seed"], r["key"]): r for r in seeds if r["opt"] == opt}
        times = {
            (r["seed"], r["key"], r["group"]): r for r in groups if r["opt"] == opt
        }
        for a, b in (
            ("nv", "mean"),
            ("nv", "qko_dx"),
            ("nv", "pair_mean"),
            ("qko_dx", "pair_mean"),
            ("mean", "pair_mean"),
        ):
            row = {"opt": opt, "base": a, "trial": b}
            for f in ("loss", "common", "late_delta", "acc_pp"):
                diffs = [values[s, b][f] - values[s, a][f] for s in SEEDS]
                row[f] = mean(diffs)
                row[f + "_sd"] = stdev(diffs)
                row[f + "_wins"] = sum(x > 0 if f == "acc_pp" else x < 0 for x in diffs)
                for s, x in zip(SEEDS, diffs, strict=True):
                    row[f + f"_{s}"] = x
            for f in ("wall", "gpu", "bwd"):
                rates = [
                    times[s, a, g][f] / times[s, b, g][f]
                    for s in SEEDS
                    for g in range(4)
                ]
                row[f + "_speed"] = audit.ratio(rates)
                row[f + "_wins"] = sum(x > 1 for x in rates)
            yield row


def read_trace(root, opt, seed, d):
    ref, fields, info = grad.read(grad.ROOT, opt, seed)
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
        r = json.loads(f["metadata"].item())
        x = f["data"].astype(float)
    assert r["meta"] == d["meta"] and tuple(r["keys"]) == KEYS[1:]
    assert r["fields"] == fields and tuple(r["steps"]) == grad.STEPS
    assert set(r["source"]) == set(d["source"]) | TRACE
    audit.verify_source(r["source"])
    assert x.shape == (25, 4, len(fields), 6, 126, 3)
    assert np.isfinite(x).all() and x.min() >= 0
    np.testing.assert_array_equal(x[:, 0], ref[:, 0])
    np.testing.assert_array_equal(
        x[..., 0], np.broadcast_to(x[:, :1, ..., 0], x[..., 0].shape)
    )
    # The last layer's O weights, shared and routed gradients are upstream of O dX.
    np.testing.assert_array_equal(
        x[:, :, 0, -1, 24:],
        np.broadcast_to(x[:, :1, 0, -1, 24:], x[:, :, 0, -1, 24:].shape),
    )
    for i, (a, b) in enumerate(zip(r["logs"], info["logs"], strict=True)):
        assert a["all"] == b["all"] and a["nv"] == b["nv"]
        for k in KEYS[1:]:
            assert a[k][:2] == b["nv"][:2] and 0 < a[k][2] < float("inf")
            if not i:
                assert a[k] == d["history"][k][0]
    return x, fields


def stages(opt, x, fields):
    t = np.array(grad.STEPS)
    for window, mask in (("first", t == 1), ("early", t <= 64), ("late", t >= 384)):
        for j, stage in enumerate(fields):
            for role in ("hidden", "q", "k", "v", "o", "shared", "routed"):
                block = x[:, mask, :, j, :, grad.SLICES[role], :].sum(axis=(-3, -2))
                relative = np.sqrt(block[..., 2] / block[..., 0])
                for i, key in enumerate(KEYS[1:]):
                    mat = block[:, :, i, :]
                    base = (
                        KEYS.index({"mean": "nv", "pair_mean": "qko_dx"}.get(key, key))
                        - 1
                    )
                    delta = relative[:, :, i] - relative[:, :, base]
                    yield {
                        "opt": opt,
                        "window": window,
                        "stage": stage,
                        "role": role,
                        "key": key,
                        "states": mat[..., 2].size,
                        **grad.metrics(mat),
                        "closer": int((mat[..., 2] < block[:, :, 0, 2]).sum()),
                        "without_mean": KEYS[base + 1],
                        "mean_improved": int((delta < 0).sum()) if base != i else None,
                        "mean_delta_pp": 100 * np.median(delta) if base != i else None,
                    }


def spikes(opt, x):
    v = x[:, :, :, 0, :, grad.SLICES["v"], :]
    norms = np.sqrt(v[..., 1] / v[..., 0])
    for j, step in enumerate(grad.STEPS):
        flags = norms[:, j, 0] > 1.10
        for i, key in enumerate(KEYS[1:]):
            ratio = norms[:, j, i]
            crossing = ratio > 1.10
            yield {
                "opt": opt,
                "step": step,
                "key": key,
                "heads": ratio.size,
                "over_110": int(crossing.sum()),
                "new": int((crossing & ~flags).sum()),
                "max": ratio.max(),
                "median": np.median(ratio),
                "flagged_error": v[:, j, i, :, :, 2][flags].sum(),
            }


def budgets(d):
    targets = {}
    for k in KEYS[1:]:
        speed = d["pairs"][f"mx_to_{k}"]["speed"]
        assert speed > 1
        targets[k] = [12 + ceil((t - 12) / speed) for t in (756, 1128, 1500)]
    return targets


def clock(root, opt, seed, d):
    path = root / f"clock_{opt}{seed}.json"
    data = json.loads(path.read_bytes())
    assert data["archive"] == audit.digest(root / f"{opt}{seed}.json")
    assert data["source"] == audit.digest(
        Path(__file__).with_name("clock_e32_out_mean.py")
    )
    assert data["targets"] == budgets(d)
    scores = data["scores"]
    assert scores["1500"]["extra"] == d["final"]["mx"]["native"]
    assert scores["1500"]["held"] == d["checks"][-1]["scores"]["mx"]
    for k, steps in data["targets"].items():
        for check, step in zip(d["checks"][-3:], steps, strict=True):
            for window in ("held", "extra") if check["step"] == 1500 else ("held",):
                y = scores[str(step)][window]
                x = d["final"][k]["native"] if window == "extra" else check["scores"][k]
                assert 0 < y[0] < 100 and 0 <= y[1] <= 1
                yield {
                    "opt": opt,
                    "seed": seed,
                    "key": k,
                    "step": check["step"],
                    "window": window,
                    "mx_step": step,
                    "loss": x[0],
                    "mx_loss": y[0],
                    "delta": x[0] - y[0],
                    "acc_pp": 100 * (x[1] - y[1]),
                }


def report(root, corpus=None, *, traces=True):
    seeds, groups, checks = [], [], []
    counts, matrix = [], []
    budgets_table = []
    common = {}
    for opt in OPTS:
        samples = []
        for seed in SEEDS:
            d = json.loads((root / f"{opt}{seed}.json").read_bytes())
            verify(d, opt, seed)
            if corpus:
                audit.validate_corpus(corpus, d, "E32")
            for name in ("init", "data", "validation"):
                assert (
                    common.setdefault((seed, name), d["meta"][name]) == d["meta"][name]
                )
            trials, windows, curve = audit.measure(d, "E32", opt, seed, keys=KEYS)
            seeds.extend(trials)
            groups.extend(windows)
            checks.extend(curve)
            if traces:
                budgets_table.extend(clock(root, opt, seed, d))
                x, fields = read_trace(root, opt, seed, d)
                samples.append(x)
        if traces:
            samples = np.stack(samples)
            matrix.extend(stages(opt, samples, fields))
            counts.extend(spikes(opt, samples))
    summary = list(audit.summary(seeds, groups, models=("E32",), keys=KEYS))
    for r in summary:
        block = [s for s in groups if r["key"] == s["key"] and s["opt"] == r["opt"]]
        for f in ("wall", "gpu", "bwd"):
            r[f + "_p95"], r[f + "_p99"] = np.quantile(
                [s[f] for s in block], [0.95, 0.99]
            )
    tables = {
        "summary": summary,
        "groups": groups,
        "checks": checks,
        "seeds": seeds,
        "pairs": list(pairs(seeds, groups)),
    }
    if traces:
        tables.update(stages=matrix, spikes=counts, clock=budgets_table)
    return tables


def dashboard(tables):
    template = Path(__file__).with_name("plot_e32_out_mean.html").read_text()
    payload = {
        k: tables[k]
        for k in ("seeds", "checks", "summary", "stages", "spikes", "clock")
    }
    return template.replace(
        "__DATA__", json.dumps(payload, allow_nan=False, separators=(",", ":"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--training-only", action="store_true")
    args = p.parse_args()
    tables = report(args.root, args.corpus, traces=not args.training_only)
    for name, rows in tables.items():
        write(args.root / f"{name}.csv", rows)
    if not args.training_only:
        (args.root / "index.html").write_text(dashboard(tables))
