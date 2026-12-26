import pytest

from benchmarks.report_situ_neighbors import combine, effects


def batch(seed, loss):
    return [
        {
            "opt": "muon",
            "basis": key,
            "seed": seed,
            "native_loss": loss,
            "native_accuracy": -loss,
            "bf16_loss": 2 * loss,
            "bf16_accuracy": -2 * loss,
        }
        for key in ("data", "time")
    ]


def test_comparison_signs_and_late_criterion():
    pairs = []
    for s, delta in zip((711, 712, 713), (0.001, 0.002, -0.001), strict=True):
        pairs.extend(effects(batch(s, 0.006), batch(s, 0.006 + delta)))
    for out in combine(pairs):
        assert out["native_loss"] == pytest.approx(0.002 / 3)
        assert out["native_loss_wins"] == out["native_accuracy_wins"] == 1
        assert not out["both_losses_nonincreasing"]


def test_reject_mixed_controls_and_duplicates():
    with pytest.raises(AssertionError):
        list(effects(batch(711, 0.005), batch(712, 0.002)))
    with pytest.raises(AssertionError):
        list(combine(batch(711, 0.005) * 3))


def test_pair_cost_uses_all_block_medians_and_keeps_sign():
    from benchmarks.compare_situ_neighbors import summary

    base = {"nv46": [10] * 4, "publish": [9] * 4}
    high = {"nv46": [10] * 4, "publish": [12] * 4}
    pair = {
        "opt": "muon",
        "phase_ms": {
            "nv46": [[3, 4, 3]] * 16,
            "publish": [[2, 4, 3]] * 12 + [[5, 4, 3]] * 4,
        },
        "groups": [base, base, base, high],
    }
    row = summary(pair)
    assert row["time_change_pct"] == pytest.approx(-10)
    assert row["group4_pct"] == pytest.approx(20)
    assert row["neighbors_forward_ms"] == 2
    assert row["nv_optimizer_ms"] == row["neighbors_optimizer_ms"] == 3
