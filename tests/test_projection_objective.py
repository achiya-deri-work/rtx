"""Time the projection forward on its own while retaining gradient validation."""

import json
from dataclasses import asdict

import pytest
import torch

from rtx.autotune.eden_projection import (
    _direct_plans,
    _forward_only,
    _pin_forward,
    tune_direct_projection,
)
from rtx.autotune.projection_phases import accept_columns, budgets, matched_control
from rtx.experimental_direct_projection import direct_projection


@pytest.mark.parametrize("prepack", [False, True, None])
def test_distinct_forward_coverage(prepack):
    for shape in ((4096, 512, 512), (4096, 512, 1536), (65536, 768, 768)):
        axes, all_plans = _direct_plans(*shape, 170, prepack)
        keys, plans = _forward_only(axes, all_plans)
        unique = {(p.prepack, p.fwd) for p in all_plans}
        assert len(plans) == len(unique)
        assert {(p.prepack, p.fwd) for p in plans} == unique
        assert set(plans).issubset(all_plans)
        if prepack is not None:
            for plan in plans:
                frozen, gradients = _pin_forward(axes, all_plans, plan.fwd)
                assert frozen["fwd"] == (plan.fwd,)
                assert set(gradients) == {p for p in all_plans if p.fwd == plan.fwd}
            with pytest.raises(ValueError, match="pinned"):
                _pin_forward(axes, all_plans, "invalid")
        for k in ("dw", "dx", "parallel"):
            assert keys[k] == (getattr(all_plans[0], k),)
    with pytest.raises(ValueError, match="objective"):
        tune_direct_projection(None, None, objective="invalid")
    with pytest.raises(ValueError, match="explicit"):
        tune_direct_projection(None, None, fixed_fwd="plain")


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0)
    or torch.cuda.get_device_properties(0).multi_processor_count < 128,
    reason="SM120 with at least 128 SMs required",
)
def test_forward_tuner_cache_and_checks(tmp_path):
    x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn_like(x[:512]).mul_(0.02)
    state = torch.cuda.get_rng_state()
    kw = {"output_dir": tmp_path, "prepack": False, "max_trials": 8}
    f = tune_direct_projection(x, w, objective="forward", **kw)
    fast = tune_direct_projection(x, w, objective="forward", **kw)
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert fast.evaluated_trials == 0 and f.config == fast.config
    assert f.evaluated_trials == 6
    assert torch.equal(
        direct_projection(x, w, **asdict(f.config)), direct_projection(x, w)
    )
    joint = tune_direct_projection(x, w, **kw)
    # Standalone forward records are reusable. Only the four gradient
    # schedules are new at this effort.
    assert joint.evaluated_trials == 4 and joint.config.fwd == f.config.fwd
    pinned = tune_direct_projection(x, w, fixed_fwd=f.config.fwd, **kw)
    assert pinned.evaluated_trials == 0 and pinned.config == joint.config
    again = tune_direct_projection(x, w, fixed_fwd=f.config.fwd, **kw)
    assert again.evaluated_trials == 0 and pinned.config == again.config
    assert torch.equal(state, torch.cuda.get_rng_state())
    obs = [
        json.loads(row)
        for row in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    assert len({r["context_id"] for r in obs}) == 2
    assert all(r["config"]["fwd"] == f.config.fwd for r in obs[6:])
    assert all(
        r["outcome"]["metadata"]["captured_steps_per_replay"] == 4 for r in obs[:6]
    )
    assert all(r["outcome"]["status"] == "ok" for r in obs)
    assert len({r["config"]["fwd"] for r in obs[:6]}) == 6
    assert all("context.workload.phase=forward" in r["features"] for r in obs[:6])
    assert all("context.workload.phase=backward" in r["features"] for r in obs[6:])


def test_retention_requires_attributable_backward_savings():
    # The candidate beats an old backward. The faster schedule can be used
    # directly without moving any work to forward.
    ordinary = {
        "baseline": 33,
        "matched": 30,
        "packed": 31,
        "backward": 20,
        "matched_backward": 22,
        "added_forward": 1,
    }
    assert not accept_columns(**ordinary)
    assert not accept_columns(**(ordinary | {"packed": 29, "backward": 22}))
    assert not accept_columns(**(ordinary | {"packed": 29, "added_forward": 2.1}))
    assert accept_columns(**(ordinary | {"packed": 29}))
    assert not accept_columns(**(ordinary | {"baseline": 28, "packed": 29}))


def test_counterfactual_preserves_backward_and_budget():
    from rtx.autotune.eden_projection import DirectSchedule

    base = DirectSchedule(fwd="handoff_3")
    candidate = DirectSchedule(True, "coop_4", "coop_3", "64x64", "dw_first")
    assert asdict(matched_control(base, candidate)) == {
        **asdict(candidate),
        "fwd": base.fwd,
        "prepack": False,
    }
    for cap in range(1, 33):
        for save in (None, True, False):
            split = list(budgets(cap, save, 6))
            assert sum(f + b for _, f, b in split) == cap
            assert all(1 <= f <= 6 for _, f, _ in split)
            assert [c for c, _, _ in split] == (
                [False, True] if save is None and cap >= 4 else [bool(save)]
            )


def test_keep_independent_dx_if_columns_only_beat_original(tmp_path):
    from dataclasses import replace

    from rtx.autotune.core import ComposableTuningResult
    from rtx.autotune.eden_projection import DirectSchedule
    from rtx.autotune.projection_phases import tune_phases

    ordinary = DirectSchedule(fwd="handoff_3")
    packed = DirectSchedule(prepack=True, fwd="coop_4", dx="coop_3")
    calls = []

    def search(phase, saved, count, seconds, directory, fwd, check):
        plan = check or (packed if saved else ordinary)
        if fwd:
            assert plan.fwd == fwd
        calls.append((phase, plan))
        f = 10 if saved else 8
        b = 20 if saved else 21 if plan.dx == "coop_3" else 25
        score = {"forward": f, "backward": b, "training": f + b}[phase]
        return ComposableTuningResult(
            plan, score, "session", "context", count, 0, {}, None
        )

    result = tune_phases(
        search,
        output_dir=tmp_path,
        prepack=None,
        max_trials=8,
        seconds=30,
        forward_count=6,
        fixed_fwd=None,
    )
    assert result.config == replace(ordinary, dx=packed.dx)
    assert result.median_ms == 29 and result.evaluated_trials == 8
    assert calls[-2:] == [("backward", result.config), ("training", result.config)]


@pytest.mark.parametrize("gpu", [0, 1])
def test_saved_column_compiled_evidence(gpu):
    from pathlib import Path
    from statistics import median

    from benchmarks.compare_situ_backward import ORDERS

    root = (
        Path(__file__).resolve().parents[1]
        / "docs/nvfp4_goal/projection_direct/transfer/retention"
    )
    trials = json.loads((root / f"search{gpu}.json").read_text())
    replays = json.loads((root / f"replay{gpu}.json").read_text())
    assert len(trials) == 3
    for t, r in zip(trials, replays, strict=True):
        assert t["shape"] == r["shape"]
        assert r["seeds"] == [711, 712, 713]
        assert r["candidate"] == t["evidence"]["columns"]["plan"]
        assert r["control"] == {
            **r["candidate"],
            "fwd": t["evidence"]["bf16"]["plan"]["fwd"],
            "prepack": False,
        }
        assert t["trials"] == t["budget"]
        assert r["replays_per_sample"] == 12
        labels = ("candidate", "control") if r["reverse"] else ("control", "candidate")
        for order, group, ratios in zip(ORDERS, r["groups"], r["ratios"], strict=True):
            assert [v[0] for v in group] == [labels[letter == "B"] for letter in order]
            for j in (1, 2, 3):
                a, b = (
                    median(v[j] for v in group if v[0] == label)
                    for label in ("control", "candidate")
                )
                assert ratios[j - 1] == pytest.approx(a / b)
        ratios = [1 / median(1 / v for v in c) for c in zip(*r["ratios"], strict=True)]
        assert ratios == pytest.approx(r["speed"])
        assert t["selected"]["prepack"] == (ratios[2] > 1) == (r["shape"][1] == 768)


def test_single_trial_retry_is_bounded_and_only_for_timing():
    from unittest.mock import patch

    from rtx.autotune.orchestrator import NoEligibleTimingError

    target = "rtx.autotune.eden_projection._tune"
    with patch(target, side_effect=[NoEligibleTimingError(), "verified"]) as trial:
        assert tune_direct_projection(None, None, max_trials=1) == "verified"
        assert trial.call_count == 2
        assert trial.call_args_list[1].args[5] <= trial.call_args_list[0].args[5]
    with patch(target, side_effect=NoEligibleTimingError()) as trial:
        with pytest.raises(NoEligibleTimingError):
            tune_direct_projection(None, None, max_trials=1)
        assert trial.call_count == 2
    with patch(target, side_effect=ValueError("invalid")) as trial:
        with pytest.raises(ValueError, match="invalid"):
            tune_direct_projection(None, None, max_trials=1)
        assert trial.call_count == 1
