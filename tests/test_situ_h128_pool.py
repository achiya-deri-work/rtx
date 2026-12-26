"""Audit data permutations, live readings and completed 32K control records."""

import numpy as np
import pytest

from benchmarks.report_situ_h128_pool import (
    BATCH,
    LIMIT,
    ROOT,
    audit,
    learning,
    load,
    order,
    sustained,
)
from benchmarks.watch_situ_h128_pool import latest, publish


def test_sustained_uses_equal_token_windows_only():
    def arm(ms):
        return {
            "experts": 128,
            "opt": "muon",
            "seed": 711,
            "fixed": [{"step": i, "ms": (i - 100) * ms} for i in range(100, 3100, 100)],
            "budget": [{"step": 3400, "ms": 5000000}],
        }

    mx, nv = arm(39), arm(30)
    row = sustained(mx, nv)
    assert row["windows"] == row["above_130"] == 29 and row["speed"] == 1.3
    assert row["nv_p99_ms"] == row["nv_p95_ms"] == row["nv_p50_ms"] == 30
    nv["fixed"][-1]["ms"] += 3000
    row = sustained(mx, nv)
    assert row["above_130"] == 28 and row["min_speed"] == 0.65
    assert row["nv_p99_ms"] == pytest.approx(51.6)
    assert row["speed"] == pytest.approx(39 * 29 / 900)


def test_order():
    from benchmarks.train_situ_h128_pool import permutation

    n = learning.END * BATCH
    base = np.arange(BATCH * LIMIT, dtype=np.int64)
    for seed in learning.SEEDS:
        p = order(seed)
        assert np.array_equal(p, permutation(seed, BATCH))
        assert np.array_equal(np.sort(p[:n]), base[:n])
        assert np.array_equal(np.sort(p[n:]), base[n:])
    assert np.array_equal(order(711), base)
    assert len({order(seed).tobytes() for seed in learning.SEEDS}) == 3


def test_log(tmp_path):
    log = tmp_path / "bench.log"
    log.write_text(
        "start 64 muon mx 711\neval 64 muon 711 mx fixed 100 100 0 0.8 0.7 0.79\n"
    )
    observations = []
    state = latest(log, observations)
    assert state["step"] == 100 and state["loss"] == 0.8
    log.write_text(log.read_text() + "start 64 muon mx 712\n")
    new = latest(log)
    assert new["step"] == 0 and new["loss"] is None
    publish(tmp_path, {"live": [new, state], "readings": observations})
    assert (tmp_path / "curves.js").is_file()
    log.with_suffix(".exit").write_text("1\n")
    assert latest(log)["state"] == "failed"


@pytest.mark.parametrize(
    "field", ["reference", "init", "permutation", "history", "validation", "tokens"]
)
def test_reject_drift(field):
    path = ROOT / "e128_muon" / "mx711.json"
    if not path.exists():
        pytest.skip("Requires the archived first E128 control")
    record = load(path)
    audit(record, ROOT, 128, "muon", 711, "mx")
    if field == "history":
        record["history"][523][0] += 0.001
    else:
        record[field] = None
    with pytest.raises(AssertionError):
        audit(record, ROOT, 128, "muon", 711, "mx")


def test_crossing_requires_both_metrics_through_last_observation():
    from benchmarks.report_situ_h128_pool import crossing

    def point(step, loss, acc):
        return {
            "experts": 64,
            "opt": "muon",
            "seed": 711,
            "basis": "data" if step == 3000 else "time",
            "mx_step": 3000 if step == 3000 else 2800,
            "nv_step": step,
            "mx_ms": 1000,
            "nv_ms": step / 4,
            "native_loss_mx": 0.6,
            "native_accuracy_mx": 81.0,
            "native_loss_nv": loss,
            "native_accuracy_nv": acc,
        }

    rows = [
        point(3000, 0.6, 81),
        point(3300, 0.59, 80.9),
        point(3400, 0.6, 81),
        point(3600, 0.57, 82),
    ]
    result = crossing(rows[::-1], "native")
    assert result["nv_step"] == 3400 and result["matching_observations"] == 2
    assert result["last_miss_step"] == 3300 and result["saved_pct"] == pytest.approx(15)
    result = crossing([*rows, point(4000, 0.61, 82)], "native")
    assert result["nv_step"] is result["saved_pct"] is None
    assert result["matching_observations"] == 0
