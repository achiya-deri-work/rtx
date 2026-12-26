"""Validate and summarize paired short prefill results on both HOME cards."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import prefill_short_mixed as study
from .report_nvfp4_tail import write

NAMES = ("nv", "mx", *study.CANDIDATES)
SIZES = (128, 512)


def load(root, stem):
    path = root / f"{stem}.json"
    if path.exists():
        return json.loads(path.read_bytes())
    return json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))


def check(doc, i):
    refs = study.references(i)
    old = refs["nv"]
    for key in ("meta", "policy", "router", "observations", "orders", "replays", "gap"):
        assert doc[key] == old[key], key
    assert doc["plans"] == old["modes"]["nv"]["plans"]
    assert len(doc["telemetry"]) == 3
    assert set(doc["modes"]) == set(NAMES)
    assert set(doc["captures"]) == {str(n) for n in SIZES}
    for name in NAMES:
        info = doc["modes"][name]
        assert {tuple(c["shape"]) for c in info["calls"]} == set(study.short.SHAPES)
        if name in refs:
            orig = refs[name]["modes"][name]
            assert orig["bytes"] == info["bytes"]
            for c in info["calls"]:
                assert (
                    next(x for x in orig["calls"] if x["shape"] == c["shape"])["hash"]
                    == c["hash"]
                )
        for n in SIZES:
            rec = doc["captures"][str(n)][name]
            if name in refs:
                oracle = refs[name]["captures"][str(n)][name]
                for key in ("hash", "loss", "accuracy", "targets"):
                    assert rec[key] == oracle[key]
            assert rec["targets"] == n * 1024
            windows = np.asarray(rec["windows"])
            assert windows.shape == (1024, 2) and np.isfinite(windows).all()
            assert (windows >= 0).all() and (windows[:, 1] <= 1).all()
            assert np.array_equal(windows[:, 1] * n, np.rint(windows[:, 1] * n))
            assert np.allclose(
                windows.mean(axis=0), [rec["loss"], rec["accuracy"]], atol=2e-7, rtol=0
            )


def uncertainty(values):
    # Draw one set of resampled windows for all paired effects.
    assert values.ndim == 3 and values.shape[0] == 1024 and values.shape[-1] == 2
    rng = np.random.default_rng(711)
    means = []
    for _ in range(100):
        sample = rng.integers(1024, size=(100, 1024))
        means.append(values[sample].mean(axis=1))
    return np.quantile(np.concatenate(means), [0.025, 0.975], axis=0)


def paired(row, i):
    audit = study.base.paired(row, bool(i))
    g = row["groups"]
    # Raw records use "nv" for the control even when comparing against MXFP8.
    speed = median(1 / x for x in g)
    return {
        "speed": speed,
        "minimum": 1 / max(g),
        "maximum": 1 / min(g),
        "wins": sum(x < 1 for x in g),
        "clear": speed >= 1.02 and max(g) < 1,
        **{
            f"{dest}_p{p}": audit[f"{src}_p{p}"]
            for dest, src in (("control", "nv"), ("candidate", "other"))
            for p in (50, 95, 99)
        },
    }


def summary(doc, i):
    check(doc, i)
    opt = doc["meta"]["opt"]
    times = []
    scores = []
    for ref in ("nv", "mx"):
        rows = doc["timings"][ref]
        assert len(rows) == len(SIZES) * len(study.CANDIDATES)
        assert {(x["tokens"], x["other"]) for x in rows} == {
            (n, m) for n in SIZES for m in study.CANDIDATES
        }
        for row in rows:
            times.append(
                {
                    "optimizer": opt,
                    "tokens": row["tokens"],
                    "mode": row["other"],
                    "control": ref,
                    **paired(row, i),
                }
            )
    for n in SIZES:
        rec = doc["captures"][str(n)]
        windows = np.array([rec[k]["windows"] for k in NAMES]).transpose(1, 0, 2)
        deltas = (windows - windows[:, :1]) * [1, 100]
        bounds = uncertainty(deltas)
        gap = rec["nv"]["loss"] - rec["mx"]["loss"]
        assert gap > 0
        for j, k in enumerate(NAMES):
            r = rec[k]
            scores.append(
                {
                    "optimizer": opt,
                    "tokens": n,
                    "mode": k,
                    "loss": r["loss"],
                    "accuracy": r["accuracy"],
                    "delta_loss": r["loss"] - rec["nv"]["loss"],
                    "loss_low": bounds[0, j, 0],
                    "loss_high": bounds[1, j, 0],
                    "delta_pp": 100 * (r["accuracy"] - rec["nv"]["accuracy"]),
                    "pp_low": bounds[0, j, 1],
                    "pp_high": bounds[1, j, 1],
                    "fraction_recovered": (rec["nv"]["loss"] - r["loss"]) / gap,
                    "storage_mib": doc["modes"][k]["bytes"] / 2**20,
                }
            )
    return times, scores


def report(root):
    docs = [load(root, f"run{i}") for i in (0, 1)]
    assert docs[0]["source"] == docs[1]["source"]
    result = [summary(doc, i) for i, doc in enumerate(docs)]
    write(root / "timings.csv", result[0][0] + result[1][0])
    write(root / "quality.csv", result[0][1] + result[1][1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
