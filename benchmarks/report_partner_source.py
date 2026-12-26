"""Rebuild the SiTU operand comparison against the archived matched gradients."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import report_masked_gradient_trace as trace

audit = trace.gradients
DEFAULT = audit.DEFAULT / "source"
MODES = ("nn", "x", "w", "wx")
SEEDS = audit.phase.SEEDS


def check_sources(hashes, names):
    assert set(hashes) == set(names)
    for name in names:
        assert (
            hashes[name]
            == sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        )


STUDY = ("masked_partner_source.py", "dense_partner_source.py")


DOWN_MODES = ("nn", "scale", "z", "both", "full")
DOWN_STUDY = (
    "masked_down_source.py",
    "dense_down_source.py",
    *STUDY,
    "masked_gradient_trace.py",
)


def training(root, opt, seed, *, down=False):
    refs = audit.load_pair(audit.DEFAULT, opt, seed)
    results = {"nn": refs["nn"]}
    for mode in DOWN_MODES if down else MODES:
        r = json.loads((root / f"{opt}{seed}_{mode}.json").read_bytes())
        assert r["grad"] == mode
        check_sources(r["study"], DOWN_STUDY if down else STUDY)
        for k in (
            "archive",
            "init",
            "data",
            "validation",
            "extra",
            "seed",
            "opt",
            "device",
            "torch",
            "source",
        ):
            assert r[k] == refs["nm"][k], k
        if mode == "nn":
            assert r["history"] == refs["nn"]["history"][:105]
            assert r["records"] == refs["nn"]["records"][:2]
            assert r["additional"] is None
            continue
        assert r["rng"] == refs["nm"]["rng"]
        assert r["history"][0][:2] == refs["nn"]["history"][0][:2]
        assert [row["step"] for row in r["records"]] == list(audit.phase.STEPS)
        h = np.array(r["history"])
        assert h.shape == (1500, 3) and np.isfinite(h).all() and (h[:, 2] > 0).all()
        results[mode] = r
    return results


def scores(root, opt, *, down=False):
    runs = [training(root, opt, seed, down=down) for seed in SEEDS]
    for readout, window in product(("native", "common"), ("extra", "late", "held")):

        def score(run, window=window, readout=readout):
            if window == "extra":
                return run["additional"][readout]
            return np.mean(
                [r[readout] for r in run["records"][-4 if window == "late" else -1 :]],
                axis=0,
            )

        ref = np.array([score(run["nn"]) for run in runs])
        for mode in DOWN_MODES if down else MODES:
            value = np.array([score(run[mode]) for run in runs])
            assert (
                np.isfinite(value).all()
                and (value[:, 0] > 0).all()
                and ((0 <= value[:, 1]) & (value[:, 1] <= 1)).all()
            )
            diff, acc = (value - ref).T
            yield {
                "opt": opt,
                "readout": readout,
                "window": window,
                "mode": mode,
                "loss": mean(value[:, 0]),
                "accuracy_pct": 100 * mean(value[:, 1]),
                "loss_delta": mean(diff),
                "sd": stdev(diff),
                "wins": sum(diff < 0),
                "acc_delta_pp": 100 * mean(acc),
                **{f"delta_{s}": x for s, x in zip(SEEDS, diff, strict=True)},
            }


def replay(root, opt, seed, *, down=False):
    base, ref = trace.read(trace.DEFAULT, opt, seed)
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        data = f["data"].astype(np.float64)
    check_sources(
        meta["source"],
        DOWN_STUDY
        if down
        else (*STUDY, "masked_gradient_trace.py", "trace_partner_source.py"),
    )
    for k in ("opt", "seed", "init", "data", "device", "torch", "fields", "steps"):
        assert base[k] == meta[k]
    modes = DOWN_MODES if down else MODES
    assert tuple(meta["modes"]) == modes and data.shape == (
        25,
        len(modes),
        len(meta["fields"]),
        6,
        28,
        6,
    )
    assert np.array_equal(data[:, 0], ref[:, 0])
    assert np.isfinite(data).all() and not data[:, :, 0, :, :, 2].any()
    if down:
        for i in (1, 2, 3):
            assert np.array_equal(data[:, 0, 1, :, :27], data[:, i, 1, :, :27])
        _, earlier = replay(DEFAULT, opt, seed)
        assert np.array_equal(data[:, 4, 1, :, :27], earlier[:, 3, 1, :, :27])
    else:
        assert np.array_equal(data[:, 0, 1, :, :25], data[:, 1, 1, :, :25])
        assert np.array_equal(data[:, 2, 1, :, :25], data[:, 3, 1, :, :25])
    return meta, data


def magnitude_share(a, b, e):
    """Sum squared length changes per matrix before dividing by total squared error."""
    lengths = ((np.sqrt(a) - np.sqrt(b)) ** 2).sum(axis=(-2, -1))
    total = e.sum(axis=(-2, -1))
    return np.divide(lengths, total, out=np.zeros_like(lengths), where=total > 0)


def diagnostics(root, opt, *, down=False):
    raw = []
    for seed in SEEDS:
        meta, x = replay(root, opt, seed, down=down)
        raw.append(x)
    x = np.stack(raw)
    roles = {
        "all": slice(None),
        "attention": slice(0, 25),
        "q": slice(0, 8),
        "k": slice(8, 16),
        "v": slice(16, 24),
        "o": slice(24, 25),
        "gate_up": slice(25, 27),
        "down": slice(27, 28),
        "situ": slice(25, 28),
    }
    for window, keep in (
        ("initial", slice(0, 1)),
        ("late", np.array(meta["steps"]) >= 384),
    ):
        for f, field in enumerate(meta["fields"]):
            if field in ("weight", "visible", "clip"):
                continue
            y = x[:, keep, :, f]
            for role, cols in roles.items():
                matrices = y[..., cols, :]
                t = trace.combine(matrices, (-3, -2))
                ratio, rel, cos = trace.ratios(t)
                a, b, e = np.moveaxis(matrices[..., :3], -1, 0)
                length = magnitude_share(a, b, e)
                by_matrix = np.sqrt(b / a)
                for i, mode in enumerate(meta["modes"]):
                    p5, p95, high = np.percentile(by_matrix[:, :, i], [5, 95, 100])
                    yield {
                        "opt": opt,
                        "window": window,
                        "role": role,
                        "field": field,
                        "mode": mode,
                        "relative_l2": np.median(rel[..., i]),
                        "norm_ratio": np.median(ratio[..., i]),
                        "cosine": np.median(cos[..., i]),
                        "magnitude_share": np.median(length[..., i]),
                        "matrix_norm_ratio_p05": p5,
                        "matrix_norm_ratio_p95": p95,
                        "matrix_norm_ratio_max": high,
                        "improved": int((rel[..., i] < rel[..., 0]).sum()),
                        "observations": rel[..., 0].size,
                    }


def local_rows(root):
    for opt, seed in product(audit.phase.OPTS, SEEDS):
        record = json.loads((root / f"local_{opt}{seed}.json").read_bytes())
        ref = audit.phase.load_pair(audit.phase.DEFAULT, opt, seed)["nn"][1]
        check_sources(record["source"], (*DOWN_STUDY, "measure_down_operands.py"))
        for k in ("opt", "seed", "device", "init", "data"):
            assert record[k] == ref[k]
        assert [(r["step"], r["block"]) for r in record["rows"]] == list(
            product((0, 384, 756, 1128, 1500), range(1, 7))
        )
        for row in record["rows"]:
            assert np.isfinite(list(row.values())).all()
            assert row["rotation"] < 1e-4
            for key in DOWN_MODES[:-1]:
                assert row[key + "_arithmetic"] < 0.004
                assert 0 <= row[key + "_floor"] <= 1
            yield {"opt": opt, "seed": seed, **row}


def report(root, *, down=False):
    for name, fn in (("scores", scores), ("replay", diagnostics)):
        audit.phase.write(
            root / f"{name}.csv",
            [row for opt in audit.phase.OPTS for row in fn(root, opt, down=down)],
        )
    if down:
        audit.phase.write(root / "operands.csv", list(local_rows(root)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--down", action="store_true")
    args = parser.parse_args()
    report(
        DEFAULT.parent / "down" if args.down and args.root == DEFAULT else args.root,
        down=args.down,
    )
