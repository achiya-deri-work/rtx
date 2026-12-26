"""Check paired D1024 replay statistics, including comparison at each logical head."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import report_masked_gradient_trace as trace
from . import report_rounding_width as study

STAGES = ("weight", "raw", "clip", "moment", "look", "solve", "update", "visible")
PAIRS = (("shadow", "nn"), ("shadow", "nearest"), ("nn", "nearest"))
SIZES = np.array([1024**2] * 4 + [1024 * 2560] * 3)
SOURCES = (
    "trace_rounding_width.py",
    "masked_gradient_trace.py",
    "masked_precision_directions.py",
    "situ_dense_muon.py",
)


def read(root, opt, seed):
    path = root / f"{opt}{seed}"
    raw = path.with_suffix(".json").read_bytes()
    record = json.loads(raw)
    study.validate(record, opt, seed)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        v = archive["data"].astype(np.float64)
    assert (
        meta["run"] == sha256(raw).hexdigest()
        and meta["opt"] == opt
        and meta["seed"] == seed
    )
    assert meta["source"] == {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__).with_name(k) for k in SOURCES)
    }
    steps = meta["steps"]
    assert steps == [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        192,
        256,
        384,
        512,
        640,
        756,
        896,
        1024,
        1128,
        1221,
        1314,
        1407,
        1500,
    ]
    fields = [k for k in STAGES if opt == "muon" or k not in ("look", "solve")]
    assert meta["fields"] == fields and tuple(meta["metrics"]) == (
        "ref_sq",
        "test_sq",
        "diff_sq",
        "ref_max",
        "test_max",
        "diff_max",
    )
    assert tuple(map(tuple, meta["pairs"])) == PAIRS
    assert v.shape == (25, 3, len(fields), 8, 52, 6)
    assert np.isfinite(v).all() and v.min() >= 0
    for step, log in zip(steps, meta["logs"], strict=True):
        assert log["nn"] == record["history"]["nn"][step - 1]
        assert log["nn"][:2] == log["shadow"][:2] == log["nearest"][:2]
        if step == 1:
            assert log["nearest"] == record["history"]["nearest"][0]
    assert not v[:, :, 0, :, :, 2].any() and not v[:, :, 0, :, :, 5].any()
    # Pairwise measurements must describe the same three tensors at every stage.
    for i in (0, 3):
        assert np.array_equal(v[:, 0, ..., i], v[:, 1, ..., i])
        assert np.array_equal(v[:, 0, ..., i + 1], v[:, 2, ..., i])
        assert np.array_equal(v[:, 1, ..., i + 1], v[:, 2, ..., i + 1])
    return np.array(steps), fields, v


def direction(v):
    """Split squared error before pooling heads, projections or blocks."""
    a, b, error = np.moveaxis(v[..., :3], -1, 0)
    radial = np.square(np.sqrt(b) - np.sqrt(a))
    assert (radial <= error + 2e-6 * (a + b)).all()
    return np.maximum(error - radial, 0)


def rows(steps, fields, v, opt):
    # Pool heads within role and sum energies before calculating relative differences.
    def combine(x, axis):
        return np.concatenate(
            (trace.combine(x[..., :6], axis), x[..., 6:].sum(axis=axis)), axis=-1
        )

    augmented = np.concatenate((v, direction(v)[..., None]), axis=-1)
    role = np.stack(
        [
            combine(x, -2)
            for x in np.split(augmented, (16, 32, 48, 49, 50, 51), axis=-2)
        ],
        axis=-2,
    )
    by_role = combine(role, -3)
    by_layer = combine(role, -2)
    total = combine(by_role, -2)
    table = []
    for window, mask in (
        ("first", steps == 1),
        ("early", steps <= 32),
        ("late", steps >= 384),
    ):
        for j, stage in enumerate(fields):
            if stage == "weight":
                continue
            for name, cell, size in (
                ("all", total, 8 * SIZES.sum()),
                *(
                    (r, by_role[..., k, :], 8 * SIZES[k])
                    for k, r in enumerate(trace.ROLES)
                ),
                *(
                    (f"block_{k + 1}", by_layer[..., k, :], SIZES.sum())
                    for k in range(8)
                ),
            ):
                data = cell[:, mask][:, :, :, j]
                a, b, c = np.moveaxis(data, 2, 0)
                paired = np.sqrt(b[..., 2] / a[..., 2])
                for index, sample in enumerate((a, b, c)):
                    denom = total[:, mask][:, :, index, j, 2]
                    table.append(
                        {
                            "optimizer": opt,
                            "window": window,
                            "reference": PAIRS[index][0],
                            "variant": PAIRS[index][1],
                            "stage": stage,
                            "role": name,
                            "observations": int(denom.size),
                            **trace.summarize(sample[..., :6], size, denom),
                            "direction_fraction": float(
                                np.median(sample[..., 6] / sample[..., 2])
                            ),
                            "nearest_to_standard_error": float(np.median(paired))
                            if index == 1
                            else None,
                            "nearest_closer": int((paired < 1).sum())
                            if index == 1
                            else None,
                        }
                    )
    return table


def report(root):
    results, widths, heads, excursions = [], [], [], []
    for opt in study.OPTS:
        samples = [read(root, opt, seed) for seed in study.SEEDS]
        steps, fields, _ = samples[0]
        wide = np.stack([s[-1] for s in samples])
        results.extend(rows(steps, fields, wide, opt))
        compact = []
        for seed in study.SEEDS:
            meta, v = trace.read(trace.DEFAULT, opt, seed)
            assert meta["fields"] == fields and np.array_equal(meta["steps"], steps)
            assert meta["pairs"]["backward"] == ["shadow", "nv"]
            compact.append(v[:, 0])
        for width, values in ((512, np.stack(compact)), (1024, wide[:, :, 0])):
            widths.extend(compare(width, opt, steps, fields, values))
            heads.extend(head_ratios(width, opt, steps, fields, values))
            excursions.extend(v_spikes(width, opt, steps, fields, values))
    study.write(root / "trace.csv", results)
    study.write(root / "widths.csv", widths)
    study.write(root / "heads.csv", heads)
    study.write(root / "spikes.csv", excursions)
    return results


def v_spikes(width, opt, steps, fields, values):
    n = width // 64
    for step, data in zip(steps, values.swapaxes(0, 1), strict=True):
        v = data[:, fields.index("raw"), :, 2 * n : 3 * n, :]
        mask = v[..., 1] > 1.1**2 * v[..., 0]
        row = {
            "width": width,
            "optimizer": opt,
            "step": step,
            "count": mask.size,
            "over_1_10": int(mask.sum()),
        }
        for stage in ("raw", "update"):
            delta = data[:, fields.index(stage), :, :, 2]
            row[stage + "_sq"] = float(delta.sum())
            row[stage + "_sq_in_heads"] = float(delta[:, :, 2 * n : 3 * n][mask].sum())
        yield row


def head_ratios(width, opt, steps, fields, values):
    """Check for local V and O norm spikes concealed by pooling over matrices."""
    n = width // 64
    for window, mask in (("all", steps >= 1), ("late", steps >= 384)):
        for stage in ("raw", "update"):
            data = values[:, mask][:, :, fields.index(stage)]
            for name, subset in (
                ("v", slice(2 * n, 3 * n)),
                ("o", slice(3 * n, 3 * n + 1)),
            ):
                ref, test = np.moveaxis(data[..., subset, :2], -1, 0)
                assert (ref > 0).all()
                ratios = np.sqrt(test / ref)
                seed, step, layer, head = np.unravel_index(
                    ratios.argmax(), ratios.shape
                )
                yield {
                    "width": width,
                    "optimizer": opt,
                    "stage": stage,
                    "window": window,
                    "role": name,
                    "count": ratios.size,
                    "median": np.median(ratios),
                    "p95": np.quantile(ratios, 0.95),
                    "p99": np.quantile(ratios, 0.99),
                    "over_1_10": (ratios > 1.10).sum(),
                    "max": ratios.max(),
                    "seed_at_max": study.SEEDS[seed],
                    "step_at_max": steps[mask][step],
                    "block_at_max": layer + 1,
                    "head_at_max": head + 1 if name == "v" else None,
                    "ref_norm_at_max": np.sqrt(ref[seed, step, layer, head]),
                    "test_norm_at_max": np.sqrt(test[seed, step, layer, head]),
                }


def compare(width, opt, steps, fields, values):
    """Use identical pooling and observations for both baseline traces."""
    heads = width // 64
    late = values[:, steps >= 384]
    ranges = {
        "all": slice(None),
        "qk": slice(0, 2 * heads),
        "v": slice(2 * heads, 3 * heads),
        "o": slice(3 * heads, 3 * heads + 1),
        "situ": slice(3 * heads + 1, None),
    }
    for j, stage in enumerate(fields):
        if stage == "weight":
            continue
        norm = late[:, :, j, ..., 2].sum(axis=(-1, -2))
        for name, selection in ranges.items():
            v = late[:, :, j, :, selection, :]
            delta = direction(v).sum(axis=(-1, -2))
            block = trace.combine(trace.combine(v, -2), -2)
            ratio, rel, cos = trace.ratios(block)
            yield {
                "width": width,
                "optimizer": opt,
                "stage": stage,
                "role": name,
                "norm_ratio": float(np.median(ratio)),
                "relative": float(np.median(rel)),
                "cosine": float(np.median(cos)),
                "direction_fraction": float(np.median(delta / block[..., 2])),
                "share": float(np.mean(block[..., 2] / norm)),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.DEFAULT)
    for r in report(p.parse_args().root):
        if (
            r["window"] == "late"
            and r["role"] == "all"
            and r["variant"] == "nearest"
            and r["reference"] == "shadow"
        ):
            print(
                r["optimizer"],
                r["stage"],
                r["relative"],
                r["nearest_to_standard_error"],
                r["nearest_closer"],
            )
