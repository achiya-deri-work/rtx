"""Validate the 16 paired draw combinations and attribute conditional variance."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from benchmarks.archive_sources import same_revision

from . import report_situ_draws as prior

base = prior.base
DEFAULT = prior.depth.DEFAULT.parent / "streams"
ROLES = ("sign", "situ", "o", "qkv")
MODES = ("nn", "fixed", "fixed_dx", "fixed_dw", "plain", "nearest")
SOURCES = (
    "masked_situ_streams.py",
    "masked_partner_source.py",
    "dense_partner_source.py",
    "masked_precision_gradients.py",
)
TRACE = (
    "trace_situ_streams.py",
    "masked_gradient_trace.py",
    "situ_draw_inputs.py",
    "situ_projection_rng.py",
)


def load(root, opt, seed):
    fields, reference = prior.load(prior.depth.DEFAULT, opt, seed)
    original, _ = base.trace.read(base.trace.DEFAULT, opt, seed)
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        stats = f["data"].astype(np.float64)
        energy = f["energy"].astype(np.float64)
    base.check_sources(meta["source"], TRACE)
    for k in ("init", "archive", "data", "device", "torch", "seed", "opt"):
        assert meta[k] == original[k]
    assert meta["roles"] == ["situ", "o", "qkv"] * 6 and meta["fields"] == fields
    assert meta["count"] == 8 and tuple(meta["steps"]) == prior.STEPS
    assert energy.shape == (7, 4, 16, len(fields), 6, 28) and stats.shape == (
        *energy.shape,
        6,
    )
    assert np.isfinite(energy).all() and energy.min() >= 0
    assert np.isfinite(stats).all() and stats.min() >= 0
    assert np.array_equal(stats[:, :, 0], reference[:, 1:9:2])
    assert np.array_equal(stats[:, :, 15], reference[:, 2:9:2])
    assert (stats[..., 0] == stats[:, :1, :1, ..., 0]).all()
    np.testing.assert_allclose(
        energy.sum(2), stats[..., 2].mean(2), rtol=5e-6, atol=1e-24
    )
    assert not energy[:, :, 4:, 0, -1, 25:].any()
    return fields, stats, energy


def allocate(values):
    """Last axis is mean squared signed contrast, in 4-bit mask order."""
    if values.shape[-1] != 16:
        raise ValueError("Four binary switches required")
    masks = range(16)
    parity = np.array([[(a & b).bit_count() % 2 for b in masks] for a in masks])
    changes = 2 * (values @ parity)
    # Shapley sum for each parity term is zero for even degree.
    # An odd term contributes equally to its active switches.
    credit = np.array(
        [
            [
                2.0 / s.bit_count() if s.bit_count() % 2 and s & (1 << i) else 0.0
                for i in range(4)
            ]
            for s in masks
        ]
    )
    shares = values @ credit
    np.testing.assert_allclose(shares.sum(-1), changes[..., 15], rtol=1e-10)
    return changes, shares


def records(root, opt, seed):
    fields, stats, energy = load(root, opt, seed)
    regions = {
        "all": (slice(None), slice(None)),
        "first": (slice(2), slice(None)),
        "last": (slice(4, 6), slice(None)),
        "v": (slice(None), slice(16, 24)),
        "o": (slice(None), slice(24, 25)),
        "gate_up": (slice(None), slice(25, 27)),
        "down": (slice(None), slice(27, 28)),
    }
    for name, (blocks, cols) in regions.items():
        sq = stats[..., blocks, cols, 2].sum(axis=(-2, -1)).mean(axis=(1, 2))
        coeff = energy[..., blocks, cols].sum(axis=(-2, -1)).mean(1).transpose(0, 2, 1)
        changes, shares = allocate(coeff)
        total = changes[..., 15]
        assert (sq > 0).all() and (total > 0).all()
        for i, step in enumerate(prior.STEPS):
            for j, field in enumerate(fields):
                row = {
                    "opt": opt,
                    "seed": seed,
                    "step": step,
                    "field": field,
                    "region": name,
                    "variance_share": total[i, j] / sq[i, j],
                }
                for k, role in enumerate(ROLES):
                    row[role] = shares[i, j, k] / total[i, j]
                    row[role + "_alone"] = changes[i, j, 1 << k] / total[i, j]
                    row[role + "_main"] = 1 - changes[i, j, 15 ^ (1 << k)] / total[i, j]
                    row[role + "_of_error"] = shares[i, j, k] / sq[i, j]
                yield row


def summarize(rows):
    for opt, field, region in sorted(
        {(r["opt"], r["field"], r["region"]) for r in rows}
    ):
        for label, keep in (("initial", (1,)), ("late", prior.STEPS[3:])):
            data = [
                r
                for r in rows
                if (r["opt"], r["field"], r["region"]) == (opt, field, region)
                and r["step"] in keep
            ]
            assert len(data) == 3 * len(keep)
            yield {
                "opt": opt,
                "window": label,
                "field": field,
                "region": region,
                **{k: np.mean([v[k] for v in data]) for k in tuple(data[0])[5:]},
                "min_sign": min(v["sign"] for v in data),
                "max_sign": max(v["sign"] for v in data),
            }


def timings(root, opt):
    from . import compare_masked_updates as timing

    record = json.loads((root / f"updates_{opt}.json").read_bytes())
    base.check_sources(
        record["source"],
        (
            *SOURCES,
            "verify_situ_streams.py",
            "situ_draw_inputs.py",
            "compare_masked_updates.py",
        ),
    )
    compiler = Path(__file__).parents[1] / "rtx" / "experimental_dense_inductor.py"
    assert same_revision(
        compiler.name, record["compiler"], sha256(compiler.read_bytes()).hexdigest()
    )
    mx = base.audit.phase.load_pair(base.audit.phase.DEFAULT, opt, 741)["mm"][1]
    for key in ("device", "torch", "init", "seed", "opt", "data", "validation"):
        assert record[key] == mx[key]
    with (
        patch.object(base, "DOWN_MODES", MODES),
        patch.object(base, "DOWN_STUDY", SOURCES),
    ):
        runs = base.training(root, opt, 741, down=True)
    keys = ("mx", *MODES)
    assert record["history"]["mx"] == mx["history"]["A"][:524]
    assert [r["step"] for r in record["checks"]] == [12, 140, 268, 396, 524]
    for key in MODES:
        assert record["history"][key] == runs[key]["history"][:524]
        counts = record["counts"][key]
        assert counts["situ"] == 6 and counts["projections"] == 12
        assert counts["changes"] == {"nn": 0, "fixed": 24, "plain": 24}.get(key, 12)
    rows = record["rows"]
    assert len(rows) == 16 * len(keys)
    for group in range(4):
        assert [r["key"] for r in rows if r["group"] == group] == timing.order(
            keys, group, opt == "adamw"
        )
    for key, pair in record["pairs"].items():
        assert pair == timing.paired(rows, *key.split("_to_"))
    for key in keys:
        samples = [r for r in rows if r["key"] == key]
        assert [r["step"] for r in samples] == list(range(44, 525, 32))
        vs_mx = timing.paired(rows, "mx", key)
        vs_nv = timing.paired(rows, "nn", key)
        yield {
            "opt": opt,
            "mode": key,
            "step_ms": median(r["wall_ms"] for r in samples),
            "peak_mib": record["setup"][key]["peak"] / 2**20,
            "vs_mx": vs_mx["speed"],
            "vs_nv": vs_nv["speed"],
            "nv_min": min(vs_nv["groups"]),
            "nv_max": max(vs_nv["groups"]),
            "mx_over_target": sum(v >= 1.3 for v in vs_mx["groups"]),
        }


def training_checks(root, opt, seed):
    runs = base.training(root, opt, seed, down=True)
    for mode in MODES:
        r = runs[mode]
        h = np.array(r["history"])
        assert h.shape == (1500, 3) and np.isfinite(h).all()
        for v in (*r["records"], r["additional"]):
            for read in ("native", "common"):
                loss, acc = v[read]
                assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
        norms = h[:, 2]
        yield {
            "opt": opt,
            "seed": seed,
            "mode": mode,
            "median": median(norms),
            "p95": np.percentile(norms, 95),
            "peak": norms.max(),
            "step": norms.argmax() + 1,
            "late": median(norms[-300:]),
            "clipped_pct": 100 * (norms + 1e-6 > 1).mean(),
        }


def report(root, *, trace_only=False):
    write = base.audit.phase.write
    rows = [
        r
        for opt in base.audit.phase.OPTS
        for seed in base.SEEDS
        for r in records(root, opt, seed)
    ]
    write(root / "samples.csv", rows)
    write(root / "shares.csv", list(summarize(rows)))
    if trace_only:
        return
    with (
        patch.object(base, "DOWN_MODES", MODES),
        patch.object(base, "DOWN_STUDY", SOURCES),
    ):
        write(
            root / "norms.csv",
            [
                r
                for opt in base.audit.phase.OPTS
                for seed in base.SEEDS
                for r in training_checks(root, opt, seed)
            ],
        )
        write(
            root / "scores.csv",
            [
                r
                for opt in base.audit.phase.OPTS
                for r in base.scores(root, opt, down=True)
            ],
        )

    write(
        root / "timing.csv",
        [r for opt in base.audit.phase.OPTS for r in timings(root, opt)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--trace-only", action="store_true")
    a = p.parse_args()
    report(a.root, trace_only=a.trace_only)
