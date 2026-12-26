"""Verify matched states, projection switches and timing order for the E32 study."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np

from . import report_masked_e32_periods as baseline
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ORDERS, ratio

ROOT = baseline.ROOT.parent / "projections"
KEYS = ("mx", "nv", "qkv", "out", "attention", "columns", "dy", "fit")
HYBRID = {"qkv": {"1536": 6}, "out": {"512": 6}, "attention": {"512": 6, "1536": 6}}
SINGLES = ("out_dw", "qkv_dw", "qkv_dx")


def sources(root, opt, seed, info):
    ctrl = {
        k: json.loads(
            (baseline.trace.ROOT / f"learning_{opt}{seed}_{k}.json").read_bytes()
        )
        for k in ("mx", "nv", "out_dx", "all")
    }
    ctrl["attention"] = json.loads(
        (baseline.ROOT / f"{opt}{seed}_attention.json").read_bytes()
    )
    for k, idx in (("qkv", (2, 7)), ("out", (3, 8))):
        d = json.loads((root / f"{opt}{seed}_{k}.json").read_bytes())
        baseline.check_source(
            d,
            (
                "masked_e32_projections",
                "masked_e32_gradients",
                "learn_masked_e32_gradients",
            ),
        )
        assert d["key"] == k and d["flags"] == [i in idx for i in range(9)]
        ctrl[k] = d
    for key, doc in ctrl.items():
        if key != "mx":
            baseline.check(doc, ctrl["nv"], info)
        assert doc["meta"] == info["meta"]
    return ctrl


def times(doc, opt, seed):
    rows = doc["rows"]
    assert len(rows) == 16 * len(KEYS)
    for k in KEYS:
        samples = [r for r in rows if r["key"] == k]
        assert [r["step"] for r in samples] == list(range(105, 1501, 93))
        for r in samples:
            ms = [r["gpu_ms"], r["wall_ms"], *r["phase_ms"]]
            assert len(ms) == 5 and np.isfinite(ms).all() and min(ms) > 0
    for i, expected in enumerate(ORDERS):
        if doc["reverse"]:
            expected = expected.translate(str.maketrans("AB", "BA"))
        group = [r for r in rows if r["group"] == i]
        for a, b in combinations(KEYS, 2):
            assert (
                "".join(
                    "A" if r["key"] == a else "B" for r in group if r["key"] in (a, b)
                )
                == expected
            )
        by_key = {}
        for k in KEYS:
            block = [r for r in group if r["key"] == k]
            phases = np.median([r["phase_ms"] for r in block], axis=0)
            by_key[k] = {
                "opt": opt,
                "seed": seed,
                "group": i,
                "key": k,
                "wall_ms": median(r["wall_ms"] for r in block),
                "gpu_ms": median(r["gpu_ms"] for r in block),
                **dict(zip(("fwd", "bwd", "optimizer"), phases, strict=True)),
            }
        for k, record in by_key.items():
            for base in ("nv", "mx"):
                record["vs_" + base] = by_key[base]["wall_ms"] / record["wall_ms"]
                record["bwd_vs_" + base] = by_key[base]["bwd"] / record["bwd"]
            yield record


def evaluate(root, opt, seed):
    trace = baseline.trace
    data, fields, info = trace.read(trace.ROOT, opt, seed)
    ctrl = sources(root, opt, seed, info)
    doc = json.loads((root / f"stack_{opt}{seed}.json").read_bytes())
    baseline.check_source(
        doc,
        (
            "train_e32_projection_fit",
            "e32_projection_fit",
            "masked_e32_nearest",
            "compare_masked_updates",
            "situ_angle",
        ),
    )
    assert doc["meta"] == ctrl["nv"]["meta"] and doc["extra"] == ctrl["nv"]["extra"]
    assert (
        doc["reverse"]
        == json.loads((baseline.ROOT / f"half_{opt}{seed}.json").read_bytes())[
            "reverse"
        ]
    )
    assert set(doc["history"]) == set(KEYS)
    assert not doc["counts"]["mx"]["seeded"]
    seeds = doc["counts"]["nv"]["seeded"]
    assert len(seeds) == 12 and set(seeds.values()) == {54}
    results = []
    for k in KEYS:
        c = doc["counts"][k]
        if k not in ("mx", "nv"):
            assert c["mx"] == HYBRID.get(k, {})
            assert c["specialized"] == {
                f: 108 for f in ("columns", "dy") if k in (f, "fit")
            }
            assert c["inline"]["situ"] == 6 and c["inline"].get(
                "projections", 0
            ) == 12 - sum(c["mx"].values())
        d = {
            **doc["final"][k],
            "meta": doc["meta"],
            "extra": doc["extra"],
            "history": doc["history"][k],
            "checks": [
                {"step": r["step"], "native": r["scores"][k]} for r in doc["checks"]
            ],
        }
        baseline.check(d, ctrl["mx" if k == "mx" else "nv"], info)
        if k in ctrl:
            assert d["history"] == ctrl[k]["history"]
            assert all(v == ctrl[k][field] for field, v in doc["final"][k].items())
            assert [r["native"] for r in d["checks"]] == [
                r["native"] for r in ctrl[k]["checks"]
            ]
        results.append(baseline.paired({"opt": opt, "seed": seed}, k, d, ctrl["nv"]))
    digest = sha256((trace.ROOT / f"{opt}{seed}.npz").read_bytes()).hexdigest()
    for k in SINGLES:
        ctrl[k] = json.loads((root / f"learning_{opt}{seed}_{k}.json").read_bytes())
    for k in ("out_dx", *SINGLES, "all"):
        rec = ctrl[k]
        assert rec["replay"] == digest and rec["key"] == k
        baseline.check_source(
            rec, ("learn_masked_e32_gradients", "masked_e32_gradients")
        )
        baseline.check(rec, ctrl["nv"], info)
        assert rec["history"][0] == info["logs"][0][k]
        results.append(
            baseline.paired({"opt": opt, "seed": seed}, k, ctrl[k], ctrl["nv"])
        )
    assert len({doc["history"][k][0][2] for k in ("nv", "dy", "columns", "fit")}) == 4
    peak = (
        [
            {
                "opt": opt,
                "key": k,
                "peak_mib": doc["setup"][k]["peak"] / 2**20,
                "resident_mib": doc["setup"][k]["resident"] / 2**20,
            }
            for k in KEYS
        ]
        if seed == SEEDS[0]
        else []
    )
    histories = {**{k: d["history"] for k, d in ctrl.items()}, **doc["history"]}
    return results, list(times(doc, opt, seed)), peak, data, fields, histories


def interactions(rows):
    for opt in OPTS:
        for seed in SEEDS:
            d = {r["key"]: r for r in rows if r["opt"] == opt and r["seed"] == seed}
            for k, left, right in (
                ("out", "out_dx", "out_dw"),
                ("qkv", "qkv_dx", "qkv_dw"),
                ("attention", "qkv", "out"),
                ("fit", "columns", "dy"),
            ):
                yield {
                    "opt": opt,
                    "seed": seed,
                    "key": k,
                    **{
                        m: d[k][m] - d[left][m] - d[right][m]
                        for m in ("delta", "common_delta", "late_delta")
                    },
                }


def speed(timings):
    for opt in OPTS:
        for k in KEYS:
            g = [r for r in timings if r["opt"] == opt and r["key"] == k]
            assert len(g) == 12
            row = {"opt": opt, "key": k}
            for f in ("wall_ms", "gpu_ms", "fwd", "bwd", "optimizer"):
                row[f] = median(x[f] for x in g)
            for f in ("vs_mx", "vs_nv", "bwd_vs_mx", "bwd_vs_nv"):
                row[f] = ratio([x[f] for x in g])
                row[f + "_wins"] = int(sum(x[f] > 1 for x in g))
            yield row


def load_dy(root, opt, seed, data, fields, histories):
    path = root / f"dy_{opt}{seed}.npz"
    with np.load(path, allow_pickle=False) as f:
        stats = f["data"].astype(float)
        info = json.loads(f["metadata"].item())
    baseline.check_source(
        info,
        (
            "trace_e32_projection_fit",
            "trace_masked_e32_gradients",
            "e32_projection_fit",
            "masked_e32_gradients",
            "situ_angle",
        ),
    )
    assert info["fields"] == fields and tuple(info["steps"]) == baseline.trace.STEPS
    assert (
        info["meta"]
        == json.loads((root / f"stack_{opt}{seed}.json").read_bytes())["meta"]
    )
    assert info["logs"][0] == histories["dy"][0]
    for step, log in zip(baseline.trace.STEPS, info["logs"], strict=True):
        assert log[:2] == histories["nv"][step - 1][:2]
        assert np.isfinite(log[2]) and log[2] > 0
    assert (
        stats.shape == data[:, 0].shape
        and np.isfinite(stats).all()
        and stats.min() >= 0
    )
    np.testing.assert_array_equal(stats[..., 0], data[:, 0, ..., 0])
    assert np.any(stats[:, 0, :6, :25, 2] != data[:, 0, 0, :6, :25, 2])
    return stats


def local(opt, data, fields):
    trace = baseline.trace
    assert data.shape[2] == len(trace.KEYS) + 1
    for window, mask in (
        ("early", np.array(trace.STEPS) <= 64),
        ("late", np.array(trace.STEPS) >= 384),
    ):
        for stage in ("raw", "update", *(["look"] if "look" in fields else [])):
            for role in ("v", "o", "hidden"):
                x = data[:, mask, :, fields.index(stage), :, trace.SLICES[role]].sum(
                    axis=(-3, -2)
                )
                for k in ("nv", "out_dx", *SINGLES, "dy"):
                    index = -1 if k == "dy" else trace.KEYS.index(k)
                    v = x[:, :, index]
                    heads = data[:, mask, index, 0, :, trace.SLICES["v"]]
                    assert heads[..., 0].min() > 0
                    yield {
                        "opt": opt,
                        "window": window,
                        "stage": stage,
                        "role": role,
                        "key": k,
                        **trace.metrics(v),
                        "states": v.shape[0] * v.shape[1],
                        "closer": int((v[..., 2] < x[:, :, 0, 2]).sum()),
                        "v_spikes": int((heads[..., 1] > 1.1**2 * heads[..., 0]).sum())
                        if stage == "raw" and role == "v"
                        else None,
                    }


WINDOWS = ((1, 64), (65, 383), (384, 1500), (1251, 1500))


def stability(opt, seed, histories):
    for k, h in histories.items():
        norm = np.asarray(h)[:, 2]
        for begin, end in WINDOWS:
            window = norm[begin - 1 : end]
            yield {
                "opt": opt,
                "key": k,
                "seed": seed,
                "start": begin,
                "end": end,
                "norm_p50": np.median(window),
                "norm_p95": np.quantile(window, 0.95),
                "norm_max": window.max(),
                "clip_rate": np.mean(window > 1),
            }


def report(root=ROOT):
    rows, groups, memory, stages, norms = [], [], [], [], []
    for opt in OPTS:
        traces = []
        for seed in SEEDS:
            values, windows, peaks, data, fields, histories = evaluate(root, opt, seed)
            norms.extend(stability(opt, seed, histories))
            dy = load_dy(root, opt, seed, data, fields, histories)
            traces.append(np.concatenate([data, dy[:, None]], axis=1))
            rows.extend(values)
            groups.extend(windows)
            memory.extend(peaks)
        stages.extend(local(opt, np.stack(traces), fields))
    return {
        "local": stages,
        "norms": norms,
        "seeds": rows,
        "summary": list(baseline.summarize(rows)),
        "groups": groups,
        "timings": list(speed(groups)),
        "memory": memory,
        "interactions": list(interactions(rows)),
    }


def render(tables):
    template = Path(__file__).with_name("plot_e32_projection_fit.html").read_text()
    data = {k: tables[k] for k in ("seeds", "local", "timings")}
    return template.replace(
        "__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    tables = report(args.root)
    (args.root / "index.html").write_text(render(tables))
    for name, records in tables.items():
        write(args.root / (name + ".csv"), records)
