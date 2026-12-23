from dataclasses import replace
from random import Random

import pytest

from rtx.autotune.core import (
    DiscreteKernelAdapter,
    KernelContext,
    Proposal,
    SearchHistory,
    evaluate_proposal,
    stable_id,
)
from rtx.autotune.effort import AutotunePolicy, make_effort_autotuner
from rtx.autotune.interactions import GroupedMutationSearch, mutation_groups
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.store import InMemoryTuningStore


def synthetic():
    # The only legal, faster schedule requires all three changes at once.
    return DiscreteKernelAdapter(
        KernelContext("test", 1, {}),
        {
            "stages": 1,
            "scale_role": "producer",
            "scale_recycle": "barrier",
            "unrelated": 11,
        },
        {"stages": (2,), "scale_role": ("consumers",), "scale_recycle": ("staged",)},
        stable_id,
        dict,
        dict,
        lambda c, k, v: dict(c, **{k: v}),
        lambda c: TrialOutcome("ok", median_ms=1.0 if c["stages"] == 1 else 0.7),
        lambda c: (
            None
            if (c["scale_recycle"] == "staged")
            == (c["scale_role"] == "consumers")
            == (c["stages"] > 1)
            else ("implementation_rejected", "incomplete")
        ),
    )


def propose(a):
    obs = evaluate_proposal(
        a, Proposal(a.initial_config, "initial"), session_id="s", sequence=0
    )
    h = SearchHistory([obs])
    search = GroupedMutationSearch(mutation_groups(a))
    return search.propose(a, h, Random(97), 1)


def test_cross_illegal_intermediates():
    a = synthetic()
    (p,) = propose(a)
    assert p.config["unrelated"] == 11
    assert p.parent_config_id == a.config_id(a.initial_config)
    assert p.metadata["without_axis"] == dict.fromkeys(a.axes)
    assert a.evaluate(p.config).median_ms == 0.7
    a.update_fn = lambda c, k, v: dict(
        c, stages=2, scale_role="consumers", scale_recycle="staged"
    )
    assert not propose(a)


def test_group_eligibility_and_identity():
    a = synthetic()
    p = AutotunePolicy.preset("quick")
    for policy, enabled in [
        (p, True),
        (replace(p, grouped_mutations=False), False),
        (replace(p, exploration_trials=0), False),
        (replace(p, search_schedule="legacy"), False),
    ]:
        t = make_effort_autotuner(a, InMemoryTuningStore(), policy)
        assert ("grouped_mutation" in t.strategies) == enabled
    assert (
        p.evidence_contract() != replace(p, grouped_mutations=False).evidence_contract()
    )
    assert (
        p.evidence_contract() == AutotunePolicy.preset("extensive").evidence_contract()
    )
    with pytest.raises(ValueError):
        replace(p, grouped_mutations=1)


def test_real_routing_and_prepared():
    from rtx.autotune.moe import make_moe_adapter
    from rtx.autotune.routing import make_routing_adapter

    def run(c):
        return TrialOutcome("ok", median_ms=1.0, timings_ms=[1.0] * 3)

    for a in (
        make_routing_adapter(4096, 32, 4, run),
        make_moe_adapter((4096, 512, 32, 512, 4, 128), run),
    ):
        (p,) = propose(a)
        assert p == propose(a)[0]
        assert a.rejection(p.config) is None
        assert len(p.metadata["without_axis"]) >= 2


def test_milestones_resume_after_trial_eight(tmp_path):
    from rtx.autotune.routing import make_routing_adapter
    from rtx.autotune.store import JsonlTuningStore

    def measure(c):
        return TrialOutcome("ok", median_ms=1.0, timings_ms=[1.0] * 3)

    a = make_routing_adapter(4096, 32, 4, measure)

    def run(leaf, trials):
        store = JsonlTuningStore(tmp_path / leaf)
        p = AutotunePolicy.preset(
            "balanced", max_trials=trials, max_seconds=120, confirmation_repeats=0
        )
        make_effort_autotuner(a, store, p).tune()
        return [(x["config_id"], x["strategy"]) for x in store.records(a.context)]

    all_rows = run("full", 16)
    assert run("split", 8) == all_rows[:8]
    assert run("split", 16) == all_rows
    assert sum(name == "grouped_mutation" for _, name in all_rows) == 3
