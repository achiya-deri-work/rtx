"""Paired norm, direction and update changes across all six hidden blocks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import report_masked_precision_gradients as gradients

phase = gradients.phase
DEFAULT = gradients.DEFAULT / "trace"
ROLES = ("q", "k", "v", "o", "gate", "up", "down")
WIDTHS = (8, 8, 8, 1, 1, 1, 1)
SIZES = np.array([512 * 512] * 4 + [512 * 1280] * 3)
PAIRS = ("backward", "local", "propagation", "trajectory", "full")


def read(root, opt, seed):
    runs = phase.load_pair(phase.DEFAULT, opt, seed)
    ref = runs["nn"][1]
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        data = archive["data"].astype(np.float64)
    assert (
        meta["source"]
        == sha256(
            Path(__file__).with_name("masked_gradient_trace.py").read_bytes()
        ).hexdigest()
    )
    for k in ("device", "opt", "torch", "seed", "archive", "init", "data"):
        assert meta[k] == ref[k]
    steps = meta["steps"]
    assert (
        sorted(set(steps)) == steps
        and len(steps) == 25
        and steps[0] == 1
        and steps[-1] == 1500
    )
    assert tuple(meta["pairs"]) == PAIRS
    assert tuple(meta["metrics"]) == (
        "ref_sq",
        "test_sq",
        "diff_sq",
        "ref_max",
        "test_max",
        "diff_max",
    )
    assert data.shape == (25, 5, 8 if opt == "muon" else 6, 6, 28, 6)
    assert np.isfinite(data).all() and data.min() >= 0
    for t, log in zip(steps, meta["logs"], strict=True):
        for k, cell in (("mx", "mm"), ("mxgrad", "nm"), ("nv", "nn")):
            arm, run = runs[cell]
            assert log[k] == run["history"][arm][t - 1]
        for k in ("shadow", "prop"):
            assert log[k][:2] == log["nv"][:2]
    assert meta["fields"][0] == "weight" and not data[:, :3, 0, :, :, 2].any()
    assert not data[0, :, 0, :, :, 2].any()
    assert not data[:, 2, 1, -1, 25:, 2].any()
    return meta, data


def combine(x, axis):
    return np.concatenate(
        (x[..., :3].sum(axis=axis), x[..., 3:].max(axis=axis)), axis=-1
    )


def ratios(x):
    a, b, e = np.moveaxis(x[..., :3], -1, 0)
    ratio = np.sqrt(b / a)
    relative = np.sqrt(e / a)
    cosine = (a + b - e) / (2 * np.sqrt(a * b))
    return ratio, relative, np.clip(cosine, -1, 1)


def summarize(x, size, denom):
    ratio, relative, cosine = ratios(x)
    share = np.divide(x[..., 2], denom, out=np.zeros_like(denom), where=denom > 0)
    return {
        "ref_rms": float(np.median(np.sqrt(x[..., 0] / size))),
        "test_rms": float(np.median(np.sqrt(x[..., 1] / size))),
        "norm_ratio": float(np.median(ratio)),
        "ratio_p95": float(np.quantile(ratio, 0.95)),
        "relative": float(np.median(relative)),
        "relative_p95": float(np.quantile(relative, 0.95)),
        "cosine": float(np.median(cosine)),
        "share": float(np.mean(share)),
        "ref_peak": float(x[..., 3].max()),
        "test_peak": float(x[..., 4].max()),
    }


def report(root):
    by_role, by_layer, curve, global_norms = [], [], [], []
    views = []
    for opt in phase.OPTS:
        meta, arrays = zip(
            *(read(root, opt, seed) for seed in phase.SEEDS), strict=True
        )
        assert all(
            r["steps"] == meta[0]["steps"] and r["fields"] == meta[0]["fields"]
            for r in meta
        )
        v = np.stack(arrays)
        steps = meta[0]["steps"]
        # Combine headwise squared norms and absolute maxima into the seven roles.
        z = np.stack(
            [combine(b, axis=-2) for b in np.split(v, np.cumsum(WIDTHS)[:-1], axis=-2)],
            axis=-2,
        )
        role = combine(z, axis=-3)
        layer = combine(z, axis=-2)
        total = combine(role, axis=-2)
        for i, pair in enumerate(PAIRS):
            for j, stage in enumerate(meta[0]["fields"]):
                if pair in ("backward", "local", "propagation") and stage == "weight":
                    continue
                base = {"opt": opt, "pair": pair, "stage": stage}
                for window, mask in (
                    ("first", np.array(steps) == 1),
                    ("early", np.array(steps) <= 32),
                    ("peak", (np.array(steps) >= 128) & (np.array(steps) <= 256)),
                    ("late", np.array(steps) >= 384),
                ):
                    denom = total[:, mask, i, j, 2]
                    cells = z[:, mask, i, j]
                    fraction = np.divide(
                        cells[..., 2],
                        denom[..., None, None],
                        out=np.zeros_like(cells[..., 2]),
                        where=denom[..., None, None] > 0,
                    )
                    metrics = [np.median(x, axis=(0, 1)) for x in ratios(cells)]
                    metrics.append(fraction.mean(axis=(0, 1)))
                    metrics.append(
                        np.median(np.sqrt(cells[..., 1] / SIZES), axis=(0, 1))
                    )
                    views.append(
                        {
                            **base,
                            "window": window,
                            "map": np.stack(metrics).round(9).tolist(),
                        }
                    )
                    for k, name in enumerate(ROLES):
                        by_role.append(
                            {
                                **base,
                                "window": window,
                                "role": name,
                                **summarize(
                                    role[:, mask, i, j, k], SIZES[k] * 6, denom
                                ),
                            }
                        )
                    for k in range(6):
                        by_layer.append(
                            {
                                **base,
                                "window": window,
                                "layer": k + 1,
                                **summarize(
                                    layer[:, mask, i, j, k], SIZES.sum(), denom
                                ),
                            }
                        )
                for t, step in enumerate(steps):
                    q = total[:, t, i, j]
                    curve.append(
                        {**base, "step": step, **summarize(q, SIZES.sum() * 6, q[:, 2])}
                    )
        for k in ("mm", "nm", "nn", "mn"):
            histories = []
            for seed in phase.SEEDS:
                key, arm = phase.load_pair(phase.DEFAULT, opt, seed)[k]
                histories.append(np.array(arm["history"][key])[:, 2])
            norms = np.stack(histories)
            for first, last in (
                (1, 1500),
                (1, 32),
                (128, 256),
                (384, 1500),
                (1201, 1500),
            ):
                ns = norms[:, first - 1 : last]
                seed, t = np.unravel_index(ns.argmax(), ns.shape)
                global_norms.append(
                    {
                        "opt": opt,
                        "cell": k,
                        "first": first,
                        "last": last,
                        "median": np.median(ns),
                        "p95": np.quantile(ns, 0.95),
                        "max": ns.max(),
                        "peak_seed": phase.SEEDS[seed],
                        "peak_step": first + t,
                        "clipped": np.mean(ns + 1e-6 > 1),
                    }
                )
    for name, rows in (
        ("roles", by_role),
        ("layers", by_layer),
        ("curve", curve),
        ("global", global_norms),
    ):
        assert all(
            np.isfinite(value)
            for r in rows
            for value in r.values()
            if not isinstance(value, str)
        )
        phase.write(root / (name + ".csv"), rows)
    template = Path(__file__).with_name("plot_masked_gradient_trace.html").read_text()
    assert template.count("__VIEWS__") == 1
    (root / "index.html").write_text(
        template.replace("__VIEWS__", json.dumps(views, allow_nan=False))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    report(parser.parse_args().root)
