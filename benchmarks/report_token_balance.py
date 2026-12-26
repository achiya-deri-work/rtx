"""Validate and summarize the D512 SiTU token balance experiments."""

import argparse
import json
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import report_partner_source as base

DEFAULT = base.DEFAULT.parent / "balance"
MODES = ("nn", "balanced", "early", "late")
SOURCES = (
    "masked_token_balance.py",
    "dense_token_balance.py",
    *base.STUDY,
    "masked_down_source.py",
    "masked_gradient_trace.py",
)
VERIFY = (*SOURCES, "verify_token_balance.py")


def operands(root):
    for opt, seed in product(base.audit.phase.OPTS, base.SEEDS):
        ref = json.loads(
            (DEFAULT.parent / "down" / f"local_{opt}{seed}.json").read_bytes()
        )
        data = []
        for name, script in (
            ("balance", "screen_down_balance.py"),
            ("reduction", "measure_down_reduction.py"),
        ):
            record = json.loads((root / f"{name}_{opt}{seed}.json").read_bytes())
            for field in ("opt", "seed", "device", "init", "data"):
                assert record[field] == ref[field]
            base.check_sources(
                record["source"], (*base.DOWN_STUDY, "measure_down_operands.py", script)
            )
            data.append(record["rows"])
        for control, screen, reduction in zip(ref["rows"], *data, strict=True):
            for key in ("step", "block", "loss", "nn_local", "both_local"):
                assert screen[key] == reduction[key] == control[key]
            assert np.isfinite(list(screen.values()) + list(reduction.values())).all()
            assert reduction["inverse_diff"] < 1e-5 and screen["proxy_pre"] < 0.003
            assert screen["nn"] == screen["nn_local"]
            yield {"opt": opt, "seed": seed, **screen, **reduction}


def replay(root, opt, seed, *, down):
    assert down
    original, ref = base.trace.read(base.trace.DEFAULT, opt, seed)
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        data = f["data"].astype(np.float64)
    base.check_sources(meta["source"], VERIFY)
    for k in ("opt", "seed", "init", "data", "device", "torch", "fields", "steps"):
        assert original[k] == meta[k]
    assert tuple(meta["modes"]) == MODES and data.shape == (
        25,
        4,
        len(meta["fields"]),
        6,
        28,
        6,
    )
    assert np.array_equal(data[:, 0], ref[:, 0]) and np.isfinite(data).all()
    assert not data[:, :, 0, :, :, 2].any()
    raw = data[:, :, meta["fields"].index("raw")]
    for i in (1, 2, 3):
        assert np.array_equal(raw[:, 0, :, :27], raw[:, i, :, :27])
    for i in (2, 3):
        for layer in range(6):
            active = layer < 2 if i == 2 else layer >= 4
            assert np.array_equal(raw[:, i, layer], raw[:, int(active), layer])
    return meta, data


def by_block(root, opt, *, down):
    samples = []
    for seed in base.SEEDS:
        meta, data = replay(root, opt, seed, down=down)
        samples.append(data[np.array(meta["steps"]) >= 384, :, :, :, 27, :])
    pooled = np.concatenate(samples, axis=0)
    for stage, field in enumerate(meta["fields"]):
        if field in ("weight", "visible", "clip"):
            continue
        ratios, differences, cos = base.trace.ratios(pooled[:, :, stage])
        for layer in range(6):
            for i, mode in enumerate(MODES[:2]):
                err = differences[:, i, layer]
                yield {
                    "opt": opt,
                    "field": field,
                    "block": layer + 1,
                    "mode": mode,
                    "relative_l2": np.median(err),
                    "norm_ratio": np.median(ratios[:, i, layer]),
                    "cosine": np.median(cos[:, i, layer]),
                    "improved": int((err < differences[:, 0, layer]).sum()),
                    "observations": len(err),
                }


def stability(root, opt, *, down):
    runs = [base.training(root, opt, seed, down=down) for seed in base.SEEDS]
    for mode in MODES:
        norms = np.stack([np.array(r[mode]["history"])[:, 2] for r in runs])
        for start, end in ((1, 1500), (1, 32), (128, 256), (384, 1500), (1201, 1500)):
            selected = norms[:, start - 1 : end]
            seed, step = np.unravel_index(selected.argmax(), selected.shape)
            yield {
                "opt": opt,
                "mode": mode,
                "first": start,
                "last": end,
                "median": np.median(selected),
                "p95": np.percentile(selected, 95),
                "max": selected.max(),
                "peak_seed": base.SEEDS[seed],
                "peak_step": step + start,
                "clipped": (selected > 1).mean(),
            }


def report(root):
    write = base.audit.phase.write
    write(root / "operands.csv", list(operands(root)))
    with (
        patch.object(base, "DOWN_MODES", MODES),
        patch.object(base, "DOWN_STUDY", SOURCES),
        patch.object(base, "replay", replay),
    ):
        for name, fn in (
            ("scores", base.scores),
            ("replay", base.diagnostics),
            ("blocks", by_block),
            ("norms", stability),
        ):
            write(
                root / f"{name}.csv",
                [
                    row
                    for opt in base.audit.phase.OPTS
                    for row in fn(root, opt, down=True)
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
