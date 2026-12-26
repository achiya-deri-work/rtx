"""Audit attention dW row interventions and compare their conditional effects."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import report_masked_e32_gradients as trace
from . import report_masked_e32_periods as periods
from .report_e32_masked import OPTS, SEEDS, write

ROOT = trace.ROOT.parent / "v_weight"
KEYS = ("nv", "qk", "v", "qkv", "o", "qko", "vo", "qkvo")
PRIOR = {"nv": "nv", "qkv": "qkv_dw", "o": "out_dw"}
SOURCES = (
    "e32_v_weight",
    "masked_e32_gradients",
    "learn_masked_e32_gradients",
    "trace_masked_e32_gradients",
    "snapshot_masked_e32",
)
SITES = ("qk", "v", "o")
COLS = ("delta", "common_delta", "late_delta", "acc_pp")


def mask(k):
    return [letter in k for letter in "qkvo"] if k != "nv" else [False] * 4


def verify_replay(data, info, old, ref):
    periods.check_source(info, SOURCES)
    assert info["meta"] == ref["meta"] and info["fields"] == ref["fields"]
    assert tuple(info["keys"]) == KEYS and info["steps"] == ref["steps"]
    assert data.shape == (len(trace.STEPS), len(KEYS), *old.shape[2:])
    assert np.isfinite(data).all() and data.min() >= 0
    np.testing.assert_array_equal(
        data[..., 0], np.broadcast_to(data[:, :1, ..., 0], data[..., 0].shape)
    )
    for k, alias in PRIOR.items():
        np.testing.assert_array_equal(
            data[:, KEYS.index(k)], old[:, trace.KEYS.index(alias)]
        )
    for logs, prior in zip(info["logs"], ref["logs"], strict=True):
        assert set(logs) == set(KEYS)
        for k, row in logs.items():
            assert row[:2] == prior["nv"][:2] and np.isfinite(row).all() and row[2] > 0
            if k in PRIOR:
                assert row == prior[PRIOR[k]]
    # At common weights and inputs the exact raw gradient must be a splice
    # of NVFP4 and full MXFP8 dW. Clipping and the solver may couple rows.
    for j, k in enumerate(KEYS):
        expected = old[:, 0, 0].copy()
        for active, letter in zip(mask(k), "qkvo", strict=True):
            if active:
                s = trace.SLICES[letter]
                expected[:, :, s] = old[:, trace.KEYS.index("dw"), 0, :, s]
        np.testing.assert_array_equal(data[:, j, 0], expected)


def read(root, opt, seed):
    old, fields, ref = trace.read(trace.ROOT, opt, seed)
    stem = f"{opt}{seed}"
    path = root / f"{stem}.npz"
    with np.load(path, allow_pickle=False) as f:
        data = f["data"].astype(float)
        info = json.loads(f["metadata"].item())
    verify_replay(data, info, old, ref)
    dig = sha256(path.read_bytes()).hexdigest()
    original = sha256((trace.ROOT / f"{stem}.npz").read_bytes()).hexdigest()
    docs = {}
    for k in (*KEYS, "mx"):
        if k in PRIOR or k == "mx":
            alias = PRIOR.get(k, k)
            folder = (
                trace.ROOT if k in ("nv", "mx") else trace.ROOT.parent / "projections"
            )
            doc = json.loads((folder / f"learning_{stem}_{alias}.json").read_bytes())
            assert doc["key"] == alias and doc["replay"] == original
            periods.check_source(
                doc, ("learn_masked_e32_gradients", "masked_e32_gradients")
            )
        else:
            doc = json.loads((root / f"{stem}_{k}.json").read_bytes())
            assert doc["key"] == k and doc["flags"] == mask(k) and doc["replay"] == dig
            periods.check_source(doc, SOURCES)
        docs[k] = doc
    nv = docs["nv"]
    target = json.loads(
        (trace.CONTROL / f"mlm{seed}{opt}{OPTS.index(opt)}.json").read_bytes()
    )
    assert nv["extra"]["targets"] == 157696 and nv["extra"]["seed"] == 19874
    for k, d in docs.items():
        assert d["meta"] == ref["meta"] and d["extra"] == nv["extra"]
        if k != "mx":
            periods.check(d, nv, ref)
            assert d["history"][0] == info["logs"][0][k]
            assert all(row["native"] and row["common"] for row in d["checks"])
            assert all(
                0 <= acc <= 1 and 0 < loss < 100 for loss, acc, _ in d["history"]
            )
        if k in ("nv", "mx"):
            label = "publish" if k == "nv" else "mx"
            assert d["history"] == target["history"][label]
            for c, t in zip(d["checks"], target["checks"], strict=True):
                assert c == {
                    "step": t["step"],
                    "native": t["validation"][label],
                    "common": t["common_mx"][label],
                }
    assert docs["mx"]["native"] == docs["mx"]["common"]
    return data, fields, docs


def local(opt, x, fields):
    for window, keep in (
        ("early", np.array(trace.STEPS) <= 64),
        ("late", np.array(trace.STEPS) >= 384),
    ):
        for stage in fields:
            sub = x[:, keep, :, fields.index(stage)]
            for role in ("q", "k", "v", "o", "attention", "hidden"):
                z = sub[:, :, :, :, trace.SLICES[role]].sum(axis=(-3, -2))
                for j, k in enumerate(KEYS):
                    y = z[:, :, j]
                    a, b, d = np.moveaxis(y, -1, 0)
                    # Decompose after pooling vectors within the indicated group.
                    length = (np.sqrt(a) - np.sqrt(b)) ** 2
                    assert (length <= d + 1e-5 * a).all()
                    yield {
                        "opt": opt,
                        "window": window,
                        "stage": stage,
                        "role": role,
                        "key": k,
                        **trace.metrics(y),
                        "direction_share": 1 - length.sum() / d.sum(),
                        "closer": int((d < z[:, :, 0, 2]).sum()),
                        "states": d.size,
                    }


def effects(by_key):
    # Paired contrasts first, average over backgrounds within each seed.
    for bit, site in enumerate(SITES):
        pairs = []
        for i, k in enumerate(KEYS):
            if i & (1 << bit):
                continue
            treatment = KEYS[i | (1 << bit)]
            row = {f: by_key[treatment][f] - by_key[k][f] for f in COLS}
            pairs.append(row)
            yield {"site": site, "background": k, **row}
        yield {
            "site": site,
            "background": "mean",
            **{f: mean(r[f] for r in pairs) for f in COLS},
        }


def aggregate(rows, by, extra=()):
    for labels in dict.fromkeys(tuple(r[k] for k in by) for r in rows):
        block = [r for r in rows if tuple(r[k] for k in by) == labels]
        assert tuple(r["seed"] for r in block) == SEEDS
        out = dict(zip(by, labels, strict=True))
        for f in (*extra, *COLS):
            v = [r[f] for r in block]
            out[f] = mean(v)
            if f in COLS:
                out[f + "_sd"] = stdev(v)
                out[f + "_wins"] = sum((z > 0 if f == "acc_pp" else z < 0) for z in v)
                out[f + "_two_min"] = mean(sorted(v)[:2])
                out[f + "_two_max"] = mean(sorted(v)[-2:])
        yield out


def report(root=ROOT):
    seeds, contrasts, stages, checks = [], [], [], []
    for opt in OPTS:
        xs = []
        for seed in SEEDS:
            x, fields, docs = read(root, opt, seed)
            xs.append(x)
            paired = {}
            ids = {"opt": opt, "seed": seed}
            for k, d in docs.items():
                row = periods.paired(ids, k, d, docs["nv"])
                row["acc_pp"] = 100 * (row["accuracy"] - docs["nv"]["native"][1])
                row["gap"] = row["loss"] - docs["mx"]["native"][0]
                seeds.append(row)
                paired[k] = row
                for c in d["checks"]:
                    checks.append(
                        {
                            **ids,
                            "key": k,
                            "step": c["step"],
                            "loss": c["native"][0],
                            "acc": c["native"][1],
                            "common": c["common"][0],
                            "common_acc": c["common"][1],
                        }
                    )
            contrasts.extend({**ids, **v} for v in effects(paired))
        stages.extend(local(opt, np.stack(xs), fields))
    return {
        "seeds": seeds,
        "checks": checks,
        "stages": stages,
        "summary": list(
            aggregate(
                seeds,
                ("opt", "key"),
                (
                    "loss",
                    "accuracy",
                    "gap",
                    "common",
                    "clip_rate",
                    "norm_p50",
                    "norm_p95",
                ),
            )
        ),
        "contrasts": contrasts,
        "effects": list(aggregate(contrasts, ("opt", "site", "background"))),
    }


def render(tables):
    data = {
        "seeds": tables["seeds"],
        "contrasts": tables["contrasts"],
        "stages": [
            {f: r[f] for f in ("opt", "window", "stage", "key", "role", "relative")}
            for r in tables["stages"]
            if r["stage"] != "look"
        ],
    }
    template = Path(__file__).with_name("plot_e32_v_weight.html").read_text()
    return template.replace(
        "__E32_RESULTS__", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    tables = report(root)
    for name, rows in tables.items():
        write(root / f"{name}.csv", rows)
    (root / "index.html").write_text(render(tables))
