"""A split between two valid series can justify one fresh search trial."""

import pytest

from rtx.autotune.first_hit import FirstHitPolicy, tune_first_hit
from rtx.autotune.measurement import runtime_timing_metadata
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.store import InMemoryTuningStore
from tests.test_autotune_coverage import Config, adapter


@pytest.mark.parametrize("case", ["recover", "disabled", "loser", "noisy", "repeated"])
def test_retry_inside_refinement_budget(case):
    a, store = adapter(), InMemoryTuningStore()
    fast, other = Config(a=1), Config(a=2)
    seen = []

    def evaluate(c):
        seen.append(c)
        t = 1.0 if c == Config() else 1.2
        if c == fast:
            t = 0.85 if seen.count(c) % 2 else 0.93
            if case == "loser" and seen.count(c) == 2:
                t = 1.05
            if seen.count(c) > 2 and case != "repeated":
                t = 0.92
        series = [t] * 7
        if c == fast and case == "noisy":
            series[0] = 2.0
        return TrialOutcome(
            "ok",
            median_ms=t,
            timings_ms=series,
            metadata=runtime_timing_metadata(series),
        )

    a.evaluator = evaluate

    def tune(count, refine=True):
        return tune_first_hit(
            a,
            store,
            [other, fast] if count > 2 else [fast],
            policy=FirstHitPolicy(max_trials=count, retry_drift=case != "disabled"),
            refine=refine,
            progress=None,
        )

    assert tune(2).config == Config()
    assert tune(2).evaluated_trials == 0
    assert tune(3, refine=False).config == Config()
    seen_before = len(seen)
    result = tune(3)
    assert result.evaluated_trials == 1
    assert seen[seen_before] == (fast if case in ("recover", "repeated") else other)
    assert result.config == (fast if case == "recover" else Config())
    assert tune(3, refine=False).config == result.config
    if case == "repeated":
        assert tune(4).evaluated_trials == 1 and seen[-1] == other
