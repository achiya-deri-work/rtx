"""Verify E32 timing and gradient studies, then rebuild their paired tables."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from benchmarks.archive_sources import same_sources

from . import report_masked_e32_gradients as trace
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import ORDERS, ratio

ROOT = trace.ROOT.parent / "periods"
ARMS = ("early", "late", "experts", "attention", "early_out_dx", "early_routed_dw")
PREFIX = {
    "early": "all",
    "late": "nv",
    "early_out_dx": "out_dx",
    "early_routed_dw": "routed_dw",
}
SPECTRUM = (1, 4, 16, 32, 64, 384, 756, 1128, 1500)
STAGES = ("look", "unit", "ns1", "ns2", "ns3", "ns4", "ns5", "actual")


def digest(name):
    return sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()


def check_source(doc, files):
    assert same_sources(
        doc["source"],
        {k + ".py": digest(k) for k in files},
        "7ec3ee950aaad99f82d476971d271fa50e8aea1303828d871abd56d6edff0654",
        "e8081430382271c6a73212211b5303bbbca1ac6ad552a827889d7a32275ec8e1",
    )


def check(doc, base, info):
    assert doc["meta"] == info["meta"] and doc["extra"] == base["extra"]
    assert doc["extra"]["targets"] == 157696 and doc["rng"] == base["rng"]
    assert doc["history"][0][:2] == base["history"][0][:2]
    h = np.asarray(doc["history"])
    assert h.shape == (1500, 3) and np.isfinite(h).all() and h[:, 2].min() > 0
    assert [v["step"] for v in doc["checks"]] == [12, 384, 756, 1128, 1500]
    for score in [doc, *doc["checks"]]:
        for k in ("native", "common"):
            if k in score:
                loss, acc = score[k]
                assert 0 < loss < 100 and 0 <= acc <= 1


def paired(row, key, d, base):
    h = np.asarray(d["history"])
    small = mean(s["native"][0] for s in d["checks"][-2:])
    base_small = mean(s["native"][0] for s in base["checks"][-2:])
    return {
        **row,
        "key": key,
        "loss": d["native"][0],
        "accuracy": d["native"][1],
        "delta": d["native"][0] - base["native"][0],
        "common": d["common"][0],
        "common_delta": d["common"][0] - base["common"][0],
        "late_delta": small - base_small,
        "clip_rate": (h[:, 2] > 1).mean(),
        "norm_p50": np.median(h[:, 2]),
        "norm_p95": np.quantile(h[:, 2], 0.95),
        "norm_max": h[:, 2].max(),
    }


def period(root, opt, seed, info, ctrl):
    docs = {k: ctrl[k] for k in ("mx", "nv", "all")}
    for k in ARMS:
        d = json.loads((root / f"{opt}{seed}_{k}.json").read_bytes())
        assert d["split"] == 64 and d["key"] == k
        check_source(
            d,
            (
                "masked_e32_periods",
                "masked_e32_gradients",
                "learn_masked_e32_gradients",
            ),
        )
        check(d, ctrl["nv"], info)
        if k in PREFIX:
            prior = ctrl[PREFIX[k]]
            assert d["history"][:64] == prior["history"][:64]
            assert d["checks"][0] == prior["checks"][0]
            assert d["history"][64][:2] == prior["history"][64][:2]
            assert d["history"][65:] != prior["history"][65:]
        docs[k] = d
    return [
        paired({"opt": opt, "seed": seed}, k, d, ctrl["nv"]) for k, d in docs.items()
    ]


def nearest(root, opt, seed, info, ctrl):
    doc = json.loads((root / f"half_{opt}{seed}.json").read_bytes())
    check_source(
        doc,
        (
            "masked_e32_nearest",
            "verify_situ_streams",
            "compare_masked_updates",
            "masked_e32_gradients",
            "learn_masked_e32_gradients",
        ),
    )
    assert doc["counts"]["nv"] == doc["counts"]["half"] and not doc["counts"]["mx"]
    assert len(doc["counts"]["half"]) == 12
    assert set(doc["counts"]["half"].values()) == {54}
    assert {k for k in doc["counts"]["half"] if k.endswith("/256")} == {
        "partner_z/8192/32/256",
        "partner_z/8192/96/256",
    }
    assert doc["meta"] == info["meta"] and doc["extra"] == ctrl["nv"]["extra"]
    for k in ("mx", "nv"):
        assert doc["history"][k] == ctrl[k]["history"]
        assert all(
            doc["final"][k][v] == ctrl[k][v] for v in ("native", "common", "rng")
        )
        assert [c["scores"][k] for c in doc["checks"]] == [
            c["native"] for c in ctrl[k]["checks"]
        ]
    d = {
        **doc["final"]["half"],
        "history": doc["history"]["half"],
        "extra": doc["extra"],
        "meta": doc["meta"],
        "checks": [
            {"step": c["step"], "native": c["scores"]["half"]} for c in doc["checks"]
        ],
    }
    check(d, ctrl["nv"], info)
    assert d["history"][0][2] != ctrl["nv"]["history"][0][2]
    rows = doc["rows"]
    assert len(rows) == 48
    keys = ("mx", "nv", "half")
    for k in keys:
        assert [r["step"] for r in rows if r["key"] == k] == list(range(105, 1501, 93))
    times = []
    for i, order in enumerate(ORDERS):
        group = [r for r in rows if r["group"] == i]
        if doc["reverse"]:
            order = order.translate(str.maketrans("AB", "BA"))
        for j, key in enumerate(keys):
            for other in keys[j + 1 :]:
                assert (
                    "".join(
                        "A" if r["key"] == key else "B"
                        for r in group
                        if r["key"] in (key, other)
                    )
                    == order
                )
        t = {"opt": opt, "seed": seed, "group": i}
        for k in keys:
            entries = [r for r in group if r["key"] == k]
            assert len(entries) == 4 and all(
                r["wall_ms"] > 0 and r["gpu_ms"] > 0 for r in entries
            )
            t[k] = median(r["wall_ms"] for r in entries)
            for p, name in enumerate(("fwd", "bwd", "update")):
                t[k + "_" + name] = median(r["phase_ms"][p] for r in entries)
        t.update(
            half_vs_nv=t["nv"] / t["half"],
            half_vs_mx=t["mx"] / t["half"],
            nv_vs_mx=t["mx"] / t["nv"],
        )
        times.append(t)
    return paired({"opt": opt, "seed": seed}, "half", d, ctrl["nv"]), times


def spectrum(root, seed, info):
    result = []
    with np.load(root / f"spectrum{seed}.npz", allow_pickle=False) as f:
        header = json.loads(f["metadata"].item())
        assert header["meta"] == info["meta"] and header["source"] == digest(
            "masked_e32_spectrum"
        )
        assert tuple(header["steps"]) == SPECTRUM and tuple(header["stages"]) == STAGES
        groups = {"v": 48, "o": 6, "shared": 18, "routed_gu": 384, "routed_down": 192}
        for group, size in groups.items():
            data = f[group].astype(float)
            error = f[group + "_error"].astype(float)
            assert data.shape == (9, 8, size, 9) and error.shape == (9, size, 2)
            assert (
                np.isfinite(data).all() and data.min() >= 0 and np.isfinite(error).all()
            )
            assert (data[:, 0, :, 4] <= 0.01001 * data[:, 0, :, 0] + 1e-15).all()
            assert (data[..., 3] <= data[..., 2] * 1.0001 + 1e-15).all()
            for i, step in enumerate(SPECTRUM):
                for j, stage in enumerate(STAGES):
                    a, b, e, radial, lo, dlo, rank, live, zero = data[i, j].sum(0)
                    assert a > 0 and b > 0 and e > 0 and live > 0
                    result.append(
                        {
                            "seed": seed,
                            "step": step,
                            "group": group,
                            "stage": stage,
                            "relative": np.sqrt(e / a),
                            "norm": np.sqrt(b / a),
                            "cosine": (a + b - e) / (2 * np.sqrt(a * b)),
                            "angular_share": 1 - radial / e,
                            "weak_energy": lo / a,
                            "weak_share": dlo / e,
                            "rank99": rank / live,
                            "live": int(live),
                            "zero_share": zero / e,
                            "fp32_vs_actual_mx": np.sqrt(error[i, :, 0].sum() / a)
                            if stage == "actual"
                            else "",
                            "fp32_vs_actual_nv": np.sqrt(error[i, :, 1].sum() / b)
                            if stage == "actual"
                            else "",
                        }
                    )
    return result


def summarize(rows):
    for opt in OPTS:
        for k in dict.fromkeys(r["key"] for r in rows):
            records = [r for r in rows if r["key"] == k and r["opt"] == opt]
            assert [r["seed"] for r in records] == list(SEEDS)
            out = {"opt": opt, "key": k}
            for name in records[0]:
                if name in ("seed", "opt", "key"):
                    continue
                x = [v[name] for v in records]
                out[name] = mean(x)
                if name.endswith("delta"):
                    out[name + "_wins"] = sum(v < 0 for v in x)
                    out[name + "_sd"] = stdev(x)
            yield out


def location(opt, traces):
    # Compare the original flagged heads. Counting just the crossings would
    # miss a large correction that lands immediately below the threshold.
    t = np.array(trace.STEPS)
    for name, sel in (
        ("first", t == 1),
        ("spike", t <= 64),
        ("post", t >= 96),
        ("late", t >= 384),
    ):
        x = np.stack(traces)[:, sel]
        heads = x[:, :, :, 0, :, trace.SLICES["v"]]
        native = heads[:, :, trace.KEYS.index("nv")]
        flagged = native[..., 1] > 1.21 * native[..., 0]
        out = {"opt": opt, "window": name, "heads": flagged.size}
        for k in ("nv", "qkv_dw", "out_dw", "out_dx", "dx"):
            v = heads[:, :, trace.KEYS.index(k)]
            out[k + "_count"] = int((v[..., 1] > 1.21 * v[..., 0]).sum())
            out[k + "_remaining"] = (
                v[flagged, 2].sum() / native[flagged, 2].sum() if flagged.any() else ""
            )
        for stage, idx in (("raw", 0), ("update", -2)):
            for group in ("hidden", "v", "o", "routed"):
                a, b, e = np.moveaxis(x[:, :, 0, idx, :, trace.SLICES[group]], -1, 0)
                radial = (np.sqrt(a) - np.sqrt(b)) ** 2
                out[stage + "_" + group + "_angular"] = np.median(
                    1 - radial.sum((2, 3)) / e.sum((2, 3))
                )
        yield out


def report(root=ROOT):
    rows, times, stages, locations = [], [], [], []
    for opt in OPTS:
        traces = []
        for seed in SEEDS:
            data, _, info = trace.read(trace.ROOT, opt, seed)
            traces.append(data)
            ctrl = {
                k: json.loads(
                    (trace.ROOT / f"learning_{opt}{seed}_{k}.json").read_bytes()
                )
                for k in ("mx", "all", "nv", "routed_dw", "out_dx")
            }
            rows.extend(period(root, opt, seed, info, ctrl))
            half, t = nearest(root, opt, seed, info, ctrl)
            rows.append(half)
            times.extend(t)
            if opt == "muon":
                stages.extend(spectrum(root, seed, info))
        locations.extend(location(opt, traces))
    return {
        "location": locations,
        "seeds": rows,
        "summary": list(summarize(rows)),
        "timing": times,
        "spectrum": stages,
    }


def render(tables):
    template = Path(__file__).with_name("plot_e32_periods.html").read_text()
    data = {k: tables[k] for k in ("seeds", "spectrum")}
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
    for opt in OPTS:
        print(
            opt,
            {
                k: ratio([r[k] for r in tables["timing"] if r["opt"] == opt])
                for k in ("nv_vs_mx", "half_vs_mx", "half_vs_nv")
            },
        )
