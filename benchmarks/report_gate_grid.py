"""Validate the gate/up scale study and regenerate tables from raw runs."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import report_partner_source as base

DEFAULT = base.DEFAULT.parent / "grid"
MODES = ("nn", "gain", "near", "near_gain", "near_pre", "near_value", "upper")
SOURCES = (
    "masked_gate_grid.py",
    "dense_gate_grid.py",
    "dense_partner_source.py",
    "masked_partner_source.py",
    "masked_precision_gradients.py",
)
SCREEN = (
    *base.DOWN_STUDY,
    "measure_down_operands.py",
    "screen_gate_grid.py",
    "dense_gate_grid.py",
    "trace_situ_chain.py",
)
VARIANTS = (
    "native",
    "high",
    "low",
    "in",
    "out",
    "clip",
    "bracket",
    "between",
    "upper",
    "lower",
    "near",
    "x_near",
    "g_near",
)


def training(root, opt, seed, *, down):
    assert down
    refs = base.audit.load_pair(base.audit.DEFAULT, opt, seed)
    runs = {"nn": refs["nn"]}
    for mode in MODES:
        r = json.loads((root / f"{opt}{seed}_{mode}.json").read_bytes())
        assert r["grad"] == mode
        base.check_sources(r["study"], SOURCES)
        expected = (
            "masked_precision_gradients.py"
            if mode in ("nn", "near_pre")
            else "masked_gate_grid.py"
        )
        assert r["source"] == r["study"][expected]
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
        ):
            assert r[k] == refs["nm"][k], k
        if mode == "nn":
            assert r["history"] == refs["nn"]["history"][:105]
            assert r["records"] == refs["nn"]["records"][:2]
            assert r["additional"] is None
            continue
        assert r["rng"] == refs["nm"]["rng"]
        assert [v["step"] for v in r["records"]] == list(base.audit.phase.STEPS)
        h = np.array(r["history"])
        assert h.shape == (1500, 3) and np.isfinite(h).all() and (h[:, 2] > 0).all()
        for v in [*r["records"], r["additional"]]:
            for field in ("native", "common"):
                loss, acc = v[field]
                assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
        runs[mode] = r
    for a, b in (("nn", "near_pre"), ("near", "near_value")):
        assert runs[a]["history"][0][:2] == runs[b]["history"][0][:2]
    return runs


def samples(root):
    for opt, seed in product(base.audit.phase.OPTS, base.SEEDS):
        d = json.loads((root / f"grid_{opt}{seed}.json").read_bytes())
        base.check_sources(d["source"], SCREEN)
        ref = json.loads(
            (DEFAULT.parent / "down" / f"local_{opt}{seed}.json").read_bytes()
        )
        for k in ("opt", "seed", "device", "init", "data"):
            assert d[k] == ref[k]
        for row, control in zip(d["rows"], ref["rows"], strict=True):
            assert all(row[k] == control[k] for k in ("step", "block", "loss"))
            assert tuple(row["variants"]) == VARIANTS
            for k, v in row["variants"].items():
                assert (
                    tuple(v) == ("pre", "jac", "dx", "dg", "out", "gain")
                    and np.isfinite(list(v.values())).all()
                )
                assert all(t > 0 for t in v.values())
                native = row["variants"]["native"]
                yield {
                    "opt": opt,
                    "seed": seed,
                    "step": row["step"],
                    "block": row["block"],
                    "case": k,
                    **v,
                    **{
                        m + "_ratio": value / native[m]
                        for m, value in v.items()
                        if m != "gain"
                    },
                }


def summarize(rows):
    for opt, case in product(base.audit.phase.OPTS, VARIANTS):
        obs = [r for r in rows if r["opt"] == opt and r["case"] == case and r["step"]]
        assert len(obs) == 72
        yield {
            "opt": opt,
            "case": case,
            **{k: median(r[k] for r in obs) for k in tuple(obs[0])[5:]},
            "better_jac": sum(r["jac_ratio"] < 1 for r in obs),
            "better_out": sum(r["out_ratio"] < 1 for r in obs),
        }


def norms(root, opt):
    runs = [training(root, opt, seed, down=True) for seed in base.SEEDS]
    for mode in MODES:
        records = np.array([r[mode]["history"] for r in runs])[:, :, 2]
        for start, stop in ((0, 1500), (0, 300), (300, 1200), (1200, 1500)):
            values = records[:, start:stop]
            seed, index = np.unravel_index(values.argmax(), values.shape)
            yield {
                "opt": opt,
                "mode": mode,
                "first": start + 1,
                "last": stop,
                "updates": values.size,
                "median": np.median(values),
                "p95": np.percentile(values, 95),
                "max": values.max(),
                "peak_seed": base.SEEDS[seed],
                "peak_step": start + index + 1,
                "clipped_pct": 100 * np.mean(values + 1e-6 > 1),
            }


def timings(root, opt):
    from . import verify_gate_grid as bench

    raw = json.loads((root / f"direct_{opt}.json").read_bytes())
    full = json.loads((root / f"updates_{opt}.json").read_bytes())
    ref = base.audit.phase.load_pair(base.audit.phase.DEFAULT, opt, 741)["mm"][1]
    runs = training(root, opt, 741, down=True)
    for data in (raw, full):
        assert all(data[k] == ref[k] for k in ("opt", "device", "torch"))
    base.check_sources(
        raw["source"],
        (
            *SOURCES,
            "verify_gate_grid.py",
            "compare_situ_mx.py",
            "compare_situ_backward.py",
            "compare_masked_updates.py",
        ),
    )
    base.check_sources(
        full["source"],
        (
            *SOURCES,
            "verify_gate_grid.py",
            "compare_down_updates.py",
            "compare_masked_updates.py",
        ),
    )
    assert (
        raw["plan"]
        == sha256(
            (bench.exp.split.phase.ROOT / "d512" / "plans.json").read_bytes()
        ).hexdigest()
    )
    assert raw["ratios"] == bench.score(raw["rows"], opt == "muon")
    assert len(raw["checks"]) == 3 and all(
        0 < v < 0.5 for c in raw["checks"] for a in c.values() for v in a
    )
    assert all(full[k] == ref[k] for k in ("init", "data", "seed"))
    assert [r["step"] for r in full["checks"]] == [12, 140, 268, 396, 524]
    assert full["history"]["mx"] == ref["history"]["A"][:524]
    for k in bench.CASES[1:]:
        assert full["history"][k] == runs[k]["history"][:524]
    for i in range(4):
        assert [
            r["key"] for r in full["rows"] if r["group"] == i
        ] == bench.full.timing.order(bench.CASES, i, opt == "adamw")
    for key, val in full["pairs"].items():
        assert bench.full.timing.paired(full["rows"], *key.split("_to_")) == val
    for key, v in raw["ratios"].items():
        yield {
            "opt": opt,
            "case": key,
            **{k: median(a) for k, a in v.items()},
            "vs_mx_step": full["pairs"]["mx_to_" + key]["speed"],
            "vs_control_step": 1.0
            if key == "nn"
            else full["pairs"]["nn_to_" + key]["speed"],
            "step_ms": median(r["wall_ms"] for r in full["rows"] if r["key"] == key),
            "peak_mib": full["setup"][key]["peak"] / 2**20,
        }


def report(root):
    write = base.audit.phase.write
    rows = list(samples(root))
    write(root / "samples.csv", rows)
    write(root / "grid.csv", list(summarize(rows)))
    write(
        root / "norms.csv",
        [row for opt in base.audit.phase.OPTS for row in norms(root, opt)],
    )
    with (
        patch.object(base, "DOWN_MODES", MODES),
        patch.object(base, "training", training),
    ):
        write(
            root / "scores.csv",
            [
                r
                for opt in base.audit.phase.OPTS
                for r in base.scores(root, opt, down=True)
            ],
        )
    write(
        root / "timings.csv",
        [r for opt in base.audit.phase.OPTS for r in timings(root, opt)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
