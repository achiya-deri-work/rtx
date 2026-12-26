"""Validate gradient forks, reconstruct the propagation factorial and summarize SiTU."""

import argparse
import json
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import report_partner_source as base

DEFAULT = base.DEFAULT.parent / "paths"
MODES = ("nn", "gate_up", "down", "mlp_dx", "attention_dx", "gate_up_dx")
SOURCES = (
    "masked_gradient_paths.py",
    "masked_precision_gradients.py",
    "masked_precision_directions.py",
    "eden_gradient_split.py",
)
TRACE = (*SOURCES, "trace_input_paths.py", "masked_gradient_trace.py")
NAMES = ("none", "mlp", "out", "mlp_out", "qkv", "mlp_qkv", "attention", "all")
STAGES = ("pre", "dy", "down_weight", "adjoint", "partner", "rounding")


def read(root, opt, seed):
    original, history = base.trace.read(base.trace.DEFAULT, opt, seed)
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        data = f["data"].astype(np.float64)
    base.check_sources(meta["source"], TRACE)
    for key in ("steps", "init", "opt", "seed", "device", "torch", "data", "archive"):
        assert meta[key] == original[key]
    assert meta["refs"] == ["all", "shadow"] and tuple(meta["modes"]) == NAMES
    assert meta["fields"] == ["raw", "update"] and data.shape == (25, 2, 8, 2, 6, 28, 6)
    assert np.isfinite(data).all() and not data[:, 0, -1, ..., 2].any()
    for i, field in enumerate(meta["fields"]):
        assert np.array_equal(
            data[:, 1, 0, i], history[:, 0, original["fields"].index(field)]
        )
    assert not data[:, 0, :, 0, -1, 25:, 2].any()
    assert not data[:, 0, 1::2, 0, -1, 24, 2].any()
    assert not data[:, 0, 3::4, 0, -1, :24, 2].any()
    return meta, data


def shapley(energy):
    # Split the change in squared error evenly across all six substitution orders.
    terms = np.zeros((*energy.shape[:-1], 3), dtype=np.float64)
    for perm in permutations(range(3)):
        subset = 0
        for i in perm:
            after = subset | (1 << i)
            terms[..., i] += energy[..., subset] - energy[..., after]
            subset = after
    terms /= 6
    np.testing.assert_allclose(
        terms.sum(-1), energy[..., 0] - energy[..., -1], rtol=1e-10, atol=1e-15
    )
    return terms


def propagation(root, opt):
    histories = []
    for seed in base.SEEDS:
        meta, x = read(root, opt, seed)
        histories.append(x)
    raw = np.stack(histories)
    roles = {
        "all": slice(None),
        "q": slice(8),
        "k": slice(8, 16),
        "v": slice(16, 24),
        "o": slice(24, 25),
        "gate_up": slice(25, 27),
        "down": slice(27, 28),
    }
    for window, keep in (
        ("initial", slice(0, 1)),
        ("late", np.array(meta["steps"]) >= 384),
    ):
        chosen = raw[:, keep]
        for (role, cols), (f, field), (r, ref) in product(
            roles.items(), enumerate(meta["fields"]), enumerate(meta["refs"])
        ):
            a = chosen[:, :, r, :, f, :, cols, :3].sum(axis=(-3, -2))
            relative = np.sqrt(a[..., 2] / a[..., 0])
            energy = a[..., 2]
            terms = shapley(energy)
            denom = energy[..., 0]
            assert (denom > 0).all()
            yield {
                "opt": opt,
                "window": window,
                "ref": ref,
                "field": field,
                "role": role,
                **{name: np.median(relative[..., i]) for i, name in enumerate(NAMES)},
                **{
                    key + "_share": np.mean(terms[..., i] / denom)
                    for i, key in enumerate(("mlp", "out", "qkv"))
                },
                "remaining_share": np.mean(energy[..., -1] / denom),
                "observations": denom.size,
            }


def local_rows(root):
    for opt, seed in product(base.audit.phase.OPTS, base.SEEDS):
        record = json.loads((root / f"chain_{opt}{seed}.json").read_bytes())
        ref = json.loads(
            (DEFAULT.parent / "down" / f"local_{opt}{seed}.json").read_bytes()
        )
        for key in ("opt", "seed", "device", "data", "init"):
            assert record[key] == ref[key]
        base.check_sources(
            record["source"],
            (
                *base.DOWN_STUDY,
                "measure_down_operands.py",
                "measure_down_reduction.py",
                "trace_situ_chain.py",
            ),
        )
        for row, control in zip(record["rows"], ref["rows"], strict=True):
            assert all(row[k] == control[k] for k in ("step", "block", "loss"))
            assert np.isfinite(list(row.values())).all()
            assert max(row["chain"], row["rotation"]) < 1e-5
            for role in ("gate", "up", "dx"):
                assert row[role + "_rounding"] < 0.004
                assert (
                    abs(sum(row[role + "_" + k + "_share"] for k in STAGES) - 1) < 1e-5
                )
            for name in ("out", "qkv"):
                assert row[name + "_rounding"] < 0.004
                assert (
                    abs(
                        sum(
                            row[name + "_" + k + "_share"]
                            for k in ("dy", "weight", "rounding")
                        )
                        - 1
                    )
                    < 1e-5
                )
            yield {"opt": opt, "seed": seed, **row}


def local_summary(rows, projection=False):
    roles = ("out", "qkv") if projection else ("gate", "up", "dx")
    labels = ("dy", "weight", "rounding") if projection else STAGES
    for opt, block, role in product(base.audit.phase.OPTS, range(7), roles):
        subset = [
            r
            for r in rows
            if r["opt"] == opt and (not block or r["block"] == block) and r["step"] > 0
        ]
        assert len(subset) == (12 if block else 72)
        yield {
            "opt": opt,
            "block": block,
            "role": role,
            "relative": np.median([row[role + "_relative"] for row in subset]),
            "ratio": np.median([row[role + "_ratio"] for row in subset]),
            **{
                k: np.mean([row[f"{role}_{k}_share"] for row in subset]) for k in labels
            },
        }


def pre_scores(folder):
    sources = (
        "masked_pre_derivative.py",
        "dense_partner_source.py",
        "masked_partner_source.py",
        "masked_precision_gradients.py",
    )
    with (
        patch.object(base, "DOWN_MODES", ("nn", "pre")),
        patch.object(base, "DOWN_STUDY", sources),
    ):
        return [
            row
            for opt in base.audit.phase.OPTS
            for row in base.scores(folder, opt, down=True)
        ]


def report(root):
    opts = base.audit.phase.OPTS
    write = base.audit.phase.write
    with (
        patch.object(base, "DOWN_MODES", MODES),
        patch.object(base, "DOWN_STUDY", SOURCES),
    ):
        write(
            root / "scores.csv",
            [row for opt in opts for row in base.scores(root, opt, down=True)],
        )
    write(
        root / "propagation.csv",
        [row for opt in opts for row in propagation(root, opt)],
    )
    rows = list(local_rows(root))
    write(root / "chain.csv", rows)
    write(root / "components.csv", list(local_summary(rows)))
    write(root / "projections.csv", list(local_summary(rows, True)))
    write(root / "pre.csv", pre_scores(root / "pre"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
