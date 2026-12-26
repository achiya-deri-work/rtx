"""Do not award the whole precision gap to whichever layer was switched last."""

from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.eden_factorial import RECIPE, STEPS, controls, driver, validate
from benchmarks.report_eden_factorial import (
    CELLS,
    contrasts,
    effects,
    pair_limit,
    shared_time,
    summarize,
)
from benchmarks.run_eden_matrix import checked

BASE = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/duration"


def test_conditional_effects_and_interaction():
    v = contrasts({"mx": 1, "projection": 4, "situ": 5, "fixed": 6})
    assert v["projection_at_mx"] == 3
    assert v["projection_at_nv"] == 1
    assert v["situ_at_mx"] == 4
    assert v["situ_at_nv"] == 2
    assert v["interaction"] == -2
    assert v["projection_mean"] + v["situ_mean"] == v["joint"] == 5


def test_all_cells_use_one_time_and_warmup():
    runs = {}
    for i, name in enumerate(CELLS):
        rows = [
            {
                "step": j,
                "tokens_per_second": i + 1,
                "native": {"loss": 1 + j / 100, "accuracy": 0.1},
            }
            for j in range(0, STEPS + 1, 100)
        ]
        del rows[1]["tokens_per_second"]
        runs[name] = {"records": rows, "batch": 1, "seq": 1}
    result = shared_time(runs)
    assert list(result) == [2600, 2700, 2800, 2900, 3000]
    last = result[STEPS]
    assert {v["seconds"] for v in last.values()} == {725}
    assert last["mx"]["update"] == 825
    assert last["mx"]["loss"] == pytest.approx(9.25)
    assert last["fixed"]["update"] == 3000


def test_crosses_reject_wrong_precision_and_source():
    arms, _ = controls(BASE, "dense32", "muon")
    reference = arms["mx"] + arms["fixed"]
    candidate = deepcopy(arms["fixed"][0])
    candidate.update(cross="projection", cross_driver=driver())

    def verify():
        return validate(candidate, "dense32", "muon", "projection", 711, reference)

    with pytest.raises(ValueError, match="mlp"):
        verify()
    candidate.update(mlp="mx_situ")
    assert verify() is candidate
    with pytest.raises(ValueError, match="mlp"):
        checked(candidate, "dense32", "muon", "fixed", 711, RECIPE, steps=STEPS)
    for field in (
        "cross_driver",
        "recipe_id",
        "train_hash",
        "init_hash",
        "projections",
    ):
        old = candidate[field]
        candidate[field] = "mixed"
        with pytest.raises(ValueError):
            verify()
        candidate[field] = old


def test_synthetic_interaction_vanishes_when_situ_has_no_effect():
    arms, _ = controls(BASE, "moe82", "adamw")
    arms.update(projection=arms["fixed"], situ=arms["mx"])
    rows = list(effects(arms))
    for r in rows:
        assert r["interaction"] == 0
        assert r["situ_mean"] == 0
        assert r["joint"] == r["projection_mean"]
    assert sum(r["window"] == "late" and r["metric"] == "loss" for r in rows) == 3


def test_seed_limits_keep_original_units():
    rows = [
        {"seed": 711 + i, "delta_loss": x, "delta_accuracy_pp": -x}
        for i, x in enumerate([0, 1, 2])
    ]
    assert pair_limit(rows, "delta_loss") == pytest.approx(1 + 2.919986 / 3**0.5)
    assert pair_limit(rows, "delta_accuracy_pp") == pytest.approx(
        -1 - 2.919986 / 3**0.5
    )
    assert summarize(rows)["delta_loss"] == 1
    with pytest.raises(ValueError):
        summarize([rows[0], rows[0], rows[1]])


def test_gpu_gaps_are_union_of_simultaneous_streams():
    from benchmarks.report_eden_dispatch import intervals

    times, families, counts = intervals(
        [
            (2_000_000, 6_000_000, "a"),
            (1_000_000, 3_000_000, "b"),
            (4_000_000, 5_000_000, "a"),
            (7_000_000, 8_000_000, "b"),
        ]
    )
    assert times == {"span_ms": 7, "covered_ms": 6, "gap_ms": 1, "kernels": 4}
    assert families == {"a": 5, "b": 3}
    assert counts == {"a": 2, "b": 2}
    with pytest.raises(ValueError):
        intervals([])


def test_optimizer_mismatch_guard_includes_moments_and_rng():
    from types import SimpleNamespace

    import torch

    from benchmarks.profile_eden_factorial import compare_states

    def runner():
        state = torch.zeros(5)
        return SimpleNamespace(
            position=11,
            case="projection",
            rng=torch.zeros(12, dtype=torch.uint8),
            tensors=lambda: iter(state),
            state=state,
        )

    direct, replay = runner(), runner()
    compare_states([direct, replay])
    replay.state[-1] = 1
    with pytest.raises(ValueError, match="optimizer"):
        compare_states([direct, replay])
    replay.state.zero_()
    replay.rng[-1] = 1
    with pytest.raises(ValueError, match="RNG"):
        compare_states([direct, replay])
