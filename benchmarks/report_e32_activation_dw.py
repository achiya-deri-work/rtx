"""Check the first-two-block operand switches and summarize paired outcomes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from . import report_e32_selective_dy as prior
from .report_e32_masked import OPTS, SEEDS, write

ROOT = prior.ROOT.parent / "activation_dw"
KEYS = ("mx", "nv", "decoded", "v", "o", "vo", "dy", "both", "qko_dx")
ROLES = KEYS[1:-1]
STEPS = (12, 384, 756, 1128, 1500)
REPLAY = (1, 16, 64, 384, 756, 1128, 1500)
WINDOW = {
    "seed": 19875,
    "targets": 315392,
    "bytes": "50990687f5244bb050ad80c4079f677332ae418fcebae216d4f8d726b266f228",
    "inputs": "bbc95912c0ab8045db1b4d19dcc7a95b16e7519ba2610117651ca7c839a7e9d8",
}
FIELDS = ("loss", "common", "prior", "prior_common", "late", "acc_pp", "common_pp")


def flags(k):
    if k not in ROLES:
        return None
    return [
        k == "nv",
        k in ("v", "vo", "both"),
        k in ("o", "vo", "both"),
        k in ("dy", "both"),
    ]


def window(stop):
    return dict(WINDOW, start=stop - 256 * 8192, stop=stop)


def corpus(path):
    from .e32_masked import corrupt

    a = np.load(path, mmap_mode="r")
    w = window(len(a) - 144 * 8192)
    assert w["start"] >= 1500 * 8192
    raw = a[w["start"] : w["stop"]].reshape(256, 16, 512)
    assert sha256(raw).hexdigest() == w["bytes"]
    assert sha256(corrupt(raw, w["seed"])).hexdigest() == w["inputs"]


def control(opt, seed):
    p = prior.ROOT / f"{opt}{seed}.json"
    d = json.loads(p.read_bytes())
    prior.verify(d, opt, seed)
    return d, prior.audit.digest(p)


def valid_pair(score):
    loss, acc = score
    assert 0 < loss < 100 and 0 <= acc <= 1


def verify(d, key, ref, digest):
    assert d["controls"] == digest and d["plan"] == ref["plan"]
    assert d["meta"] == ref["meta"] and d["key"] == key
    assert d["window"] == window(ref["extra"]["start"])
    assert d["flags"] == flags(key)
    assert len(d["preflight"]) == 4 and all(0 <= v < 0.01 for v in d["preflight"])
    assert d["visits"] == [[[0, 0], [0, 1], [1, 0], [1, 1]]] * 9
    assert set(d["source"]) == set(ref["source"]) | {
        "train_e32_activation_dw.py",
        "trace_e32_selective_dy.py",
        "e32_masked.py",
        "masked_e32_gradients.py",
        "compare_situ_published_model.py",
    }
    prior.audit.verify_source(d["source"])
    m = np.array(d["history"])
    assert (
        m.shape == (1500, 3)
        and np.isfinite(m).all()
        and (m[:, [0, 2]] > 0).all()
        and ((m[:, 1] >= 0) & (m[:, 1] <= 1)).all()
    )
    assert [r["step"] for r in d["checks"]] == list(STEPS)
    for r in d["checks"]:
        valid_pair(r["native"])
    for name in ("prior", "fresh"):
        assert set(d[name]) == {"native", "common"}
        for score in d[name].values():
            valid_pair(score)
        if key == "mx":
            assert d[name]["native"] == d[name]["common"]
    parent = key if key == "mx" else "nv"
    assert d["rng"] == ref["final"][parent]["rng"]
    assert d["history"][0][:2] == ref["history"][parent][0][:2]
    if key in ("nv", "mx", "qko_dx"):
        assert d["history"] == ref["history"][key]
        assert dict(d["prior"], rng=d["rng"]) == ref["final"][key]
        assert all(
            r["native"] == old["scores"][key]
            for r, old in zip(d["checks"], ref["checks"], strict=True)
        )


def trajectory(opt, seed, key, h, reference):
    diff = h - reference
    for start, stop in (
        (0, 12),
        (12, 64),
        (64, 192),
        (192, 384),
        (384, 756),
        (756, 1128),
        (1128, 1500),
    ):
        sample = h[start:stop]
        delta = diff[start:stop]
        yield {
            "opt": opt,
            "seed": seed,
            "key": key,
            "first": start + 1,
            "last": stop,
            "loss": sample[:, 0].mean(),
            "delta": delta[:, 0].mean(),
            "mean_abs_delta": np.abs(delta[:, 0]).mean(),
            "accuracy": sample[:, 1].mean(),
            "median_norm": np.median(sample[:, 2]),
            "p95_norm": np.quantile(sample[:, 2], 0.95),
            "max_norm": sample[:, 2].max(),
            "clip_rate": np.mean(sample[:, 2] > 1),
        }


def measure(opt, seed, root):
    ref, digest = control(opt, seed)
    rows, checks, first, training = [], [], {}, []
    native = np.asarray(ref["history"]["nv"])
    for key in KEYS:
        d = json.loads((root / f"{opt}{seed}_{key}.json").read_bytes())
        verify(d, key, ref, digest)
        first[key] = d["history"][0][2]
        h = np.array(d["history"])
        training.extend(trajectory(opt, seed, key, h, native))
        changed = np.flatnonzero((h != native).any(axis=1))
        if key != "nv":
            assert len(changed)
        tag = {"opt": opt, "seed": seed, "key": key}
        rows.append(
            {
                **tag,
                "loss": d["fresh"]["native"][0],
                "common": d["fresh"]["common"][0],
                "prior": d["prior"]["native"][0],
                "prior_common": d["prior"]["common"][0],
                "late": mean(r["native"][0] for r in d["checks"][-2:]),
                "acc_pp": 100 * d["fresh"]["native"][1],
                "common_pp": 100 * d["fresh"]["common"][1],
                "train_last100": h[-100:, 0].mean(),
                "norm": np.median(h[-250:, 2]),
                "clip": np.mean(h[:, 2] > 1),
                "peak_norm": h[:, 2].max(),
                "first_metric_change": int(changed[0] + 1) if len(changed) else None,
            }
        )
        checks.extend(
            {
                **tag,
                "step": r["step"],
                "loss": r["native"][0],
                "accuracy": r["native"][1],
            }
            for r in d["checks"]
        )
    return rows, checks, first, training


def summarize(seeds):
    for opt in OPTS:
        for key in KEYS:
            selected = [r for r in seeds if r["opt"] == opt and r["key"] == key]
            assert [r["seed"] for r in selected] == list(SEEDS)
            yield {
                "opt": opt,
                "key": key,
                **{
                    f: mean(r[f] for r in selected)
                    for f in selected[0]
                    if f not in ("key", "opt", "seed", "first_metric_change")
                },
            }


def contrasts(seeds):
    for opt in OPTS:
        trials = {(r["seed"], r["key"]): r for r in seeds if r["opt"] == opt}
        pairs = (
            [("nv", k) for k in KEYS if k != "nv"]
            + [("decoded", k) for k in ("o", "v", "vo", "dy", "both")]
            + [("dy", "vo"), ("dy", "both"), ("vo", "both"), ("v", "vo"), ("o", "vo")]
        )
        for a, b in pairs:
            row = {"opt": opt, "base": a, "trial": b}
            for f in FIELDS:
                d = [trials[s, b][f] - trials[s, a][f] for s in SEEDS]
                row.update(
                    {
                        f: mean(d),
                        f + "_sd": stdev(d),
                        f + "_wins": sum(
                            (x > 0 if f.endswith("pp") else x < 0) for x in d
                        ),
                        f + "_two_min": mean(sorted(d)[:2]),
                        f + "_two_max": mean(sorted(d)[1:]),
                    }
                )
                if f in ("loss", "common"):
                    row.update(
                        {f + "_" + str(s): v for s, v in zip(SEEDS, d, strict=True)}
                    )
            yield row


def interactions(seeds):
    """Average over both orders of switching each operand, paired within seed."""
    for opt in OPTS:
        for seed in SEEDS:
            t = {r["key"]: r for r in seeds if r["opt"] == opt and r["seed"] == seed}
            for field in FIELDS:
                for a, b, ab in (("v", "o", "vo"), ("vo", "dy", "both")):
                    base = t["decoded"][field]
                    first = t[a][field] - base
                    second = t[b][field] - base
                    joint = t[ab][field] - base
                    residual = joint - first - second
                    yield {
                        "opt": opt,
                        "seed": seed,
                        "metric": field,
                        "a": a,
                        "b": b,
                        "together": ab,
                        "a_first": first,
                        "a_second": joint - second,
                        "b_first": second,
                        "b_second": joint - first,
                        "a_mean": first + residual / 2,
                        "b_mean": second + residual / 2,
                        "interaction": residual,
                        "joint": joint,
                    }


def verify_replay(d, ref, first):
    assert d["meta"] == ref["meta"] and d["plan"] == ref["plan"]
    assert set(d["source"]) == {
        "train_e32_activation_dw.py",
        "replay_e32_activation_dw.py",
        "compare_situ_published_model.py",
        "masked_e32_gradients.py",
    }
    prior.audit.verify_source(d["source"])
    assert [r["step"] for r in d["rows"]] == list(REPLAY)
    fields = {"raw", "moment", "update"}
    if ref["meta"]["opt"] == "muon":
        fields.add("look")
    assert len({r["unchanged"] for r in d["rows"]}) == 1
    for row in d["rows"]:
        assert len(row["decode_error"]) == 4 and all(
            0 <= v < 0.01 for v in row["decode_error"]
        )
        assert row["unchanged"] >= 6 * 8 - 2
        assert set(row["stats"]) == set(row["norms"]) == set(ROLES)
        assert row["norms"]["nv"] == ref["history"]["nv"][row["step"] - 1][2]
        if row["step"] == 1:
            assert row["norms"] == {k: first[k] for k in ROLES}
        for key, t in row["stats"].items():
            assert set(t) == fields and 0 < row["norms"][key] < float("inf")
            for field, z in t.items():
                assert len(z) == 4
                for j, (a, b, e) in enumerate(z):
                    assert np.isfinite([a, b, e]).all() and min(a, b) > 0 and e >= 0
                    assert a == row["stats"]["both"][field][j][0]
                    assert (
                        np.sqrt(a) - np.sqrt(b)
                    ) ** 2 <= e + 1e-6 * a and e <= 2.00001 * (a + b)
                    if key == "both":
                        assert e == 0 and a == b
                    if field == "raw" and key in ("v", "o"):
                        source = "vo" if key == "vovo"[j] else "decoded"
                        assert [a, b, e] == row["stats"][source][field][j]
                    if field == "raw" and key != "both":
                        assert e > 0


def states(opt, seed, doc):
    for r in doc["rows"]:
        for key, fields in r["stats"].items():
            for stage, values in fields.items():
                for site, j in (("v", 0), ("o", 1)):
                    for layer in (0, 1, 2):
                        z = np.array(values)[j::2]
                        a, b, e = z.sum(0) if layer == 0 else z[layer - 1]
                        yield {
                            "opt": opt,
                            "seed": seed,
                            "step": r["step"],
                            "key": key,
                            "stage": stage,
                            "site": site,
                            "layer": layer,
                            "relative": np.sqrt(e / a),
                            "norm_ratio": np.sqrt(b / a),
                            "cosine": (a + b - e) / (2 * np.sqrt(a * b)),
                            "gradient_norm": r["norms"][key],
                        }


def by_stage(rows):
    groups = {}
    for r in rows:
        window = "early" if r["step"] <= 64 else "late"
        tag = (r["opt"], window, r["stage"], r["site"], r["layer"], r["key"])
        groups.setdefault(tag, []).append(r)
    for (opt, window, stage, site, layer, key), g in groups.items():
        assert len(g) == (9 if window == "early" else 12)
        yield {
            "opt": opt,
            "window": window,
            "stage": stage,
            "site": site,
            "layer": layer,
            "key": key,
            "states": len(g),
            **{
                f: median(r[f] for r in g) for f in ("relative", "norm_ratio", "cosine")
            },
        }


def render(tables):
    data = {
        "seeds": tables["seeds"],
        "stages": tables["stages"],
        "training": tables["training"],
        "states": [
            {
                k: r[k]
                for k in ("opt", "seed", "site", "step", "layer", "key", "relative")
            }
            for r in tables["states"]
            if r["stage"] == "update"
        ],
    }
    src = Path(__file__).with_name("plot_e32_activation_dw.html").read_text()
    return src.replace(
        "__ACTIVATION_DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)
    )


def report(root=ROOT):
    seeds, checks, replays, training = [], [], [], []
    for opt in OPTS:
        for seed in SEEDS:
            rows, curve, first, trace = measure(opt, seed, root)
            training.extend(trace)
            seeds.extend(rows)
            checks.extend(curve)
            d = json.loads((root / f"replay_{opt}{seed}.json").read_bytes())
            ref, _ = control(opt, seed)
            verify_replay(d, ref, first)
            replays.extend(states(opt, seed, d))
    return {
        "seeds": seeds,
        "checks": checks,
        "training": training,
        "summary": list(summarize(seeds)),
        "pairs": list(contrasts(seeds)),
        "interactions": list(interactions(seeds)),
        "states": replays,
        "stages": list(by_stage(replays)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    if args.corpus:
        corpus(args.corpus)
    tables = report(args.root)
    for name, rows in tables.items():
        write(args.root / f"{name}.csv", rows)
    (args.root / "index.html").write_text(render(tables))
