"""Audit repeated CUDA draws and decompose mean squared disagreement."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import report_situ_depth as depth

base = depth.base
STEPS = (1, 12, 96, 384, 756, 1128, 1500)
COUNT = 8


def load(root, opt, seed):
    original, ref = base.trace.read(base.trace.DEFAULT, opt, seed)
    with np.load(root / f"draws_{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        data = f["data"].astype(np.float64)
    base.check_sources(
        meta["source"], ("masked_gradient_trace.py", "trace_situ_draws.py")
    )
    for key in ("device", "opt", "seed", "torch", "archive", "init", "data"):
        assert meta[key] == original[key]
    fields = ["raw", "update"] + (["look", "solve"] if opt == "muon" else [])
    assert (
        tuple(meta["steps"]) == STEPS
        and meta["count"] == COUNT
        and meta["fields"] == fields
    )
    assert data.shape == (len(STEPS), COUNT + 2, len(fields), 6, 28, 6)
    assert np.isfinite(data).all() and data.min() >= 0
    idx = [original["steps"].index(s) for s in STEPS]
    for i, k in enumerate(fields):
        assert np.array_equal(data[:, 0, i], ref[idx, 0, original["fields"].index(k)])
    for k in (0, 3):
        assert (data[..., k] == data[:, :1, ..., k]).all()
    return fields, data


def parts(draw_sq, mean_sq):
    # Sum of squared residuals about the sample mean, divided by n-1.
    n = draw_sq.shape[-1]
    if n < 2:
        raise ValueError("At least two independent draws are required")
    mse = draw_sq.mean(-1)
    variance = (mse - mean_sq) * n / (n - 1)
    return mse, variance, mse - variance


def records(root, opt):
    regions = {
        "all": (slice(None), slice(None)),
        "first": (slice(2), slice(None)),
        "last": (slice(4, 6), slice(None)),
        "v": (slice(None), slice(16, 24)),
        "o": (slice(None), slice(24, 25)),
        "gate_up": (slice(None), slice(25, 27)),
        "down": (slice(None), slice(27, 28)),
    }
    for seed in base.SEEDS:
        fields, data = load(root, opt, seed)
        for name, (blocks, cols) in regions.items():
            squared = data[:, :, :, blocks, cols, :3].sum(axis=(-3, -2))
            ref = squared[:, 0, :, 0]
            mse, variance, persistent = parts(
                squared[:, 1:-1, :, 2].transpose(0, 2, 1), squared[:, -1, :, 2]
            )
            assert (
                (ref > 0).all() and (mse > 0).all() and (variance >= -1e-5 * mse).all()
            )
            for i, step in enumerate(STEPS):
                for j, field in enumerate(fields):
                    yield {
                        "opt": opt,
                        "seed": seed,
                        "step": step,
                        "field": field,
                        "region": name,
                        "original_relative": np.sqrt(squared[i, 0, j, 2] / ref[i, j]),
                        "one_rms": np.sqrt(mse[i, j] / ref[i, j]),
                        "mean8_relative": np.sqrt(squared[i, -1, j, 2] / ref[i, j]),
                        "draw_share": variance[i, j] / mse[i, j],
                        "repeatable_share": persistent[i, j] / mse[i, j],
                        "one_sq": mse[i, j],
                        "ref_sq": ref[i, j],
                        "variance": variance[i, j],
                        "persistent_sq": persistent[i, j],
                    }


def report(root):
    write = base.audit.phase.write
    rows = [r for opt in base.audit.phase.OPTS for r in records(root, opt)]
    write(root / "draws.csv", rows)
    pooled = []
    for opt, field, region in sorted(
        {(r["opt"], r["field"], r["region"]) for r in rows}
    ):
        for label, keep in (("initial", (1,)), ("late", STEPS[3:])):
            selected = [
                r
                for r in rows
                if (r["opt"], r["field"], r["region"]) == (opt, field, region)
                and r["step"] in keep
            ]
            assert len(selected) == len(keep) * 3
            pooled.append(
                {
                    "opt": opt,
                    "field": field,
                    "region": region,
                    "window": label,
                    **{
                        k: np.median([r[k] for r in selected])
                        for k in (
                            "original_relative",
                            "one_rms",
                            "mean8_relative",
                            "draw_share",
                            "repeatable_share",
                        )
                    },
                    "min_share": min(r["draw_share"] for r in selected),
                    "max_share": max(r["draw_share"] for r in selected),
                }
            )
    write(root / "noise.csv", pooled)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=depth.DEFAULT)
    report(p.parse_args().root)
