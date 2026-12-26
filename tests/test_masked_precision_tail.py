"""Precision switch scoring can be verified on CPU with distinct synthetic losses."""

from itertools import product

import pytest

from benchmarks import report_masked_precision_tail as study


def fake_scores():
    # An additive model assigns different costs to starting and ending in NVFP4.
    # NVFP4 evaluation adds a third cost independent of either training segment.
    tails = (0, 12, 93, 372, 1128, 1407, 1488)
    for opt, split, seed, n, finish, readout in product(
        study.OPTS, study.SPLITS, study.SEEDS, tails, ("mx", "nv"), ("mx", "nv")
    ):
        prefix = finish if not n else ("mx" if finish == "nv" else "nv")
        loss = (
            1
            + 0.04 * (prefix == "nv")
            + 0.01 * (finish == "nv")
            + 0.005 * (readout == "nv")
        )
        yield {
            "width": 512,
            "opt": opt,
            "split": split,
            "seed": seed,
            "tail_steps": n,
            "finish": finish,
            "readout": readout,
            "loss": loss,
            "acc": 1 - loss / 2,
        }


def test_effects_hold_evaluation_fixed():
    records = list(study.effects(list(fake_scores()), (12, 93, 372, 1128, 1407, 1488)))
    assert len(records) == 2 * 2 * 3 * 6 * 2
    for r in records:
        assert r["prefix_effect"] == pytest.approx(0.04)
        assert r["suffix_effect"] == pytest.approx(0.01)
        assert r["interaction"] == pytest.approx(0)


def test_comparison_swaps_early_and_late_budgets():
    data = list(fake_scores())
    # The last 12 higher precision updates and the first 12 must be paired.
    for row in data:
        if row["tail_steps"] == 1488 and row["finish"] == "nv":
            row["loss"] += 0.002
    pairs = list(study.matched_budget(data))
    assert len(pairs) == 2 * 2 * 6 * 3
    for p in pairs:
        effect = -0.03
        if p["readout"] == "native":
            effect += 0.005
        if p["mx_updates"] == 12:
            effect += 0.002
        assert p["first_minus_last_loss"] == pytest.approx(effect)
        assert p["first_minus_last_loss_wins"] == 3
        assert p["first_minus_last_acc_wins"] == 3
    with pytest.raises(AssertionError):
        list(study.matched_budget(data + data[:1]))
