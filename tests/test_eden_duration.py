"""Controls, paired timing and endpoint checks for the longer training experiment."""

from copy import deepcopy

import pytest

from benchmarks.eden_duration import STEPS
from benchmarks.eden_matrix import SEEDS
from benchmarks.report_eden_duration import METRICS, paired, summarize


def example(arm, seed, throughput):
    rows = []
    for step in range(0, STEPS + 1, 100):
        metric = {"loss": 4 - step / 1000, "accuracy": step / 5000}
        row = {"step": step, "common": metric, "native": metric}
        if step:
            row.update(grad_norm_max=1, clipped=10, peak_allocated=2**30)
        if step > 100:
            row["tokens_per_second"] = throughput
        rows.append(row)
    return {
        "records": rows,
        "seed": seed,
        "optim_recipe": {"lr": 0.0003},
        "train_hash": "a",
        "init_hash": str(seed),
        "batch": 16,
        "seq": 512,
        "steps": STEPS,
        "projections": arm,
    }


def test_training_time_excludes_first_interval_and_honors_shorter_arm():
    a, b = example("mx", 711, 8192), example("fixed", 711, 16384)
    a["records"][1]["peak_allocated"] = 2**35
    b["records"][-1]["native"] = {"loss": 1.05, "accuracy": 0.59}
    curve, s = paired(a, b)
    assert curve[-1]["tokens"] == 24576000
    assert s["seconds_after_warmup"] == 1450
    assert s["mx_time_step"] == 1550 and s["nv_time_step"] == 3000
    assert s["speedup"] == 2
    assert s["equal_time_loss_gap"] == pytest.approx(-1.4)
    assert s["late_time_loss_gap"] == pytest.approx(-1.34)
    assert s["delta_loss"] == pytest.approx(0.05)
    assert s["late_delta_loss"] == pytest.approx(0.01)
    assert s["delta_common_loss"] == 0
    assert s["delta_accuracy_pp"] == pytest.approx(-1)
    assert s["mx_peak_gib"] == 1
    assert s["nv_clipped_pct"] == 10


def test_refuse_unmatched_pairs():
    mx = example("mx", 711, 8192)
    nv = example("fixed", 711, 8192)
    for key, value in (
        ("init_hash", "z"),
        ("train_hash", "b"),
        ("optim_recipe", {}),
        ("seed", 712),
        ("projections", "mx"),
    ):
        with pytest.raises(ValueError):
            paired(mx, {**nv, key: value})
    for idx, key, value in ((0, "common", {}), (1, "clipped", 101), (5, "step", 401)):
        other = deepcopy(nv)
        other["records"][idx][key] = value
        with pytest.raises(ValueError):
            paired(mx, other)


def test_limits_require_both_metrics_for_three_independent_seeds():
    gate = {"loss": 0.01, "accuracy_pp": 0.1}
    rows = [
        {
            "model": "dense32",
            "optimizer": "muon",
            "seed": seed,
            **{"delta_" + k: 0 for k in METRICS},
        }
        for seed in SEEDS
    ]
    assert summarize(rows, gate)["within"]
    with pytest.raises(ValueError):
        summarize([rows[0]] * 3, gate)
    for k, v in (("delta_loss", 0.02), ("delta_accuracy_pp", -0.2)):
        bad = deepcopy(rows)
        bad[-1][k] = v
        assert not summarize(bad, gate)["within"]
