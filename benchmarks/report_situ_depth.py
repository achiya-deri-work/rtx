"""Reconstruct the matched D512 depth study, including control identities."""

import argparse
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import report_gate_grid as grid
from . import report_gradient_paths as paths

base = grid.base
DEFAULT = grid.DEFAULT.parent / "depth"
SOURCES = (
    *grid.SOURCES,
    "masked_situ_depth.py",
    "dense_token_balance.py",
    "masked_gradient_paths.py",
    "eden_gradient_split.py",
    "masked_precision_directions.py",
)
MODES = (
    "nn",
    "mx_first",
    "mx_last",
    "near_first",
    "near_last",
    "joint_first",
    "joint_all",
)
SCORED = (*MODES, "mx_all", "near_all")
REPLAY = (
    "nn",
    "mx_first",
    "mx_last",
    "mx_all",
    "save_first",
    "save_last",
    "save_all",
    "both_first",
    "both_all",
)
TIMED = ("mx", "nn", "near_first", "near_last", "joint_first", "joint_all", "near_all")


def training(root, opt, seed, *, down):
    assert down
    ref = grid.training(grid.DEFAULT, opt, seed, down=True)
    runs = {"nn": ref["nn"], "near_all": ref["near"]}
    full = json.loads((paths.DEFAULT / f"{opt}{seed}_gate_up_dx.json").read_bytes())
    runs["mx_all"] = full
    for mode in (*MODES, "mx_all"):
        r = (
            full
            if mode == "mx_all"
            else json.loads((root / f"{opt}{seed}_{mode}.json").read_bytes())
        )
        assert r["grad"] == ("gate_up_dx" if mode == "mx_all" else mode)
        base.check_sources(r["study"], paths.SOURCES if mode == "mx_all" else SOURCES)
        script = (
            "masked_precision_gradients.py"
            if mode in ("nn", "mx_all")
            else "masked_gate_grid.py"
        )
        assert r["source"] == r["study"][script]
        for key in (
            "device",
            "opt",
            "seed",
            "torch",
            "archive",
            "init",
            "data",
            "validation",
            "extra",
        ):
            assert r[key] == ref["near"][key], key
        if mode == "nn":
            assert r["history"] == runs["nn"]["history"][:105]
            assert r["records"] == runs["nn"]["records"][:2] and r["additional"] is None
            continue
        assert r["rng"] == ref["near"]["rng"]
        assert [v["step"] for v in r["records"]] == list(base.audit.phase.STEPS)
        h = np.asarray(r["history"])
        assert h.shape == (1500, 3) and np.isfinite(h).all()
        assert (
            (h[:, 0] > 0).all()
            and ((0 <= h[:, 1]) & (h[:, 1] <= 1)).all()
            and (h[:, 2] > 0).all()
        )
        for row in (*r["records"], r["additional"]):
            for k in ("native", "common"):
                loss, acc = row[k]
                assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
        runs[mode] = r
    for name, parent in (
        ("mx_first", "nn"),
        ("mx_last", "nn"),
        ("mx_all", "nn"),
        ("joint_first", "near_first"),
        ("joint_all", "near_all"),
    ):
        assert runs[name]["history"][0][:2] == runs[parent]["history"][0][:2]
    return runs


def read(root, opt, seed):
    original, ref = base.trace.read(base.trace.DEFAULT, opt, seed)
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        data = f["data"].astype(np.float64)
    base.check_sources(
        meta["source"], (*SOURCES, "masked_gradient_trace.py", "trace_situ_depth.py")
    )
    for key in ("device", "opt", "seed", "torch", "archive", "init", "data", "steps"):
        assert meta[key] == original[key]
    fields = ["raw", "update"] + (["look", "solve"] if opt == "muon" else [])
    assert tuple(meta["modes"]) == REPLAY and meta["fields"] == fields
    assert data.shape == (25, len(REPLAY), len(fields), 6, 28, 6)
    assert np.isfinite(data).all() and data.min() >= 0
    for i, k in enumerate(fields):
        assert np.array_equal(data[:, 0, i], ref[:, 0, original["fields"].index(k)])
    for i, k in enumerate(REPLAY):
        if k.endswith("_first"):
            assert np.array_equal(data[:, i, 0, 2:], data[:, 0, 0, 2:])
        if k.startswith("mx_"):
            assert np.array_equal(data[:, i, 0, -1, 27], data[:, 0, 0, -1, 27])
        if k.startswith("both_"):
            j = REPLAY.index(k.replace("both", "save"))
            assert np.array_equal(data[:, i, 0, :, :27], data[:, j, 0, :, :27])
    return meta, data


def diagnostics(root, opt):
    raw = []
    for seed in base.SEEDS:
        meta, data = read(root, opt, seed)
        raw.append(data)
    arr = np.stack(raw)
    regions = {
        "all": (slice(None), slice(None)),
        "first": (slice(2), slice(None)),
        "middle": (slice(2, 4), slice(None)),
        "last": (slice(4, 6), slice(None)),
        "v": (slice(None), slice(16, 24)),
        "o": (slice(None), slice(24, 25)),
        "gate_up": (slice(None), slice(25, 27)),
        "down": (slice(None), slice(27, 28)),
    }
    for window, keep in (
        ("initial", slice(0, 1)),
        ("late", np.array(meta["steps"]) >= 384),
    ):
        selected = arr[:, keep]
        for field_index, field in enumerate(meta["fields"]):
            for region, (blocks, cols) in regions.items():
                pooled = base.trace.combine(
                    selected[:, :, :, field_index, blocks, cols], (-3, -2)
                )
                ratio, rel, cos = base.trace.ratios(pooled)
                for i, mode in enumerate(REPLAY):
                    yield {
                        "opt": opt,
                        "window": window,
                        "field": field,
                        "region": region,
                        "mode": mode,
                        "relative_l2": np.median(rel[..., i]),
                        "norm_ratio": np.median(ratio[..., i]),
                        "cosine": np.median(cos[..., i]),
                        "improved": int((rel[..., i] < rel[..., 0]).sum()),
                        "observations": rel[..., 0].size,
                    }


def timing(root, opt):
    from . import compare_masked_updates as bench

    runs = training(root, opt, 741, down=True)
    mx = base.audit.phase.load_pair(base.audit.phase.DEFAULT, opt, 741)["mm"][1]
    d = json.loads((root / f"updates_{opt}.json").read_bytes())
    base.check_sources(
        d["source"],
        (
            *SOURCES,
            "verify_situ_depth.py",
            "compare_down_updates.py",
            "compare_masked_updates.py",
        ),
    )
    assert all(
        d[k] == mx[k] for k in ("device", "opt", "torch", "seed", "data", "init")
    )
    assert d["history"]["mx"] == mx["history"]["A"][:524]
    assert [r["step"] for r in d["checks"]] == [12, 140, 268, 396, 524]
    assert len(d["rows"]) == len(TIMED) * 16
    for i in range(4):
        assert [r["key"] for r in d["rows"] if r["group"] == i] == bench.order(
            TIMED, i, opt == "adamw"
        )
    for k, pair in d["pairs"].items():
        assert pair == bench.paired(d["rows"], *k.split("_to_"))
    for mode in TIMED:
        rows = [r for r in d["rows"] if r["key"] == mode]
        assert [r["step"] for r in rows] == list(range(44, 525, 32))
        if mode != "mx":
            assert d["history"][mode] == runs[mode]["history"][:524]
        vs_mx = bench.paired(d["rows"], "mx", mode)
        vs_nv = bench.paired(d["rows"], "nn", mode)
        yield {
            "opt": opt,
            "mode": mode,
            "step_ms": median(r["wall_ms"] for r in rows),
            "peak_mib": d["setup"][mode]["peak"] / 2**20,
            "vs_mx": vs_mx["speed"],
            "vs_nv": vs_nv["speed"],
            "nv_min": min(vs_nv["groups"]),
            "nv_max": max(vs_nv["groups"]),
        }


def trajectory(root, opt):
    runs = [training(root, opt, seed, down=True) for seed in base.SEEDS]
    for mode in SCORED:
        norms = np.array([run[mode]["history"] for run in runs])[:, :, 2]
        start = 0
        for index, step in enumerate(base.audit.phase.STEPS):
            segment = norms[:, start:step]
            rows = [run[mode]["records"][index] for run in runs]
            controls = [run["nn"]["records"][index] for run in runs]
            result = {
                "opt": opt,
                "mode": mode,
                "start": start + 1,
                "step": step,
                "norm_median": np.median(segment),
                "norm_p95": np.percentile(segment, 95),
                "norm_max": segment.max(),
                "clipped_pct": 100 * np.mean(segment + 1e-6 > 1),
            }
            for name in ("native", "common"):
                value = np.array([r[name][0] for r in rows])
                ctrl = np.array([r[name][0] for r in controls])
                result[name] = value.mean()
                result[f"{name}_delta"] = (value - ctrl).mean()
                result[f"{name}_wins"] = int((value < ctrl).sum())
            result["readout_delta"] = result["native_delta"] - result["common_delta"]
            yield result
            start = step
        assert start == norms.shape[1]


def report(root):
    write = base.audit.phase.write
    opts = base.audit.phase.OPTS
    with (
        patch.object(base, "training", training),
        patch.object(base, "DOWN_MODES", SCORED),
    ):
        write(
            root / "scores.csv",
            [r for opt in opts for r in base.scores(root, opt, down=True)],
        )
    write(root / "trajectory.csv", [r for opt in opts for r in trajectory(root, opt)])
    write(root / "replay.csv", [r for opt in opts for r in diagnostics(root, opt)])
    write(root / "timing.csv", [r for opt in opts for r in timing(root, opt)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
