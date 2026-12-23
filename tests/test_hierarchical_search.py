from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest

from rtx.autotune import _opening
from rtx.autotune._conditional import estimate, keys, prior, reverse
from rtx.autotune._hierarchy import backend, plateau, reorder, representatives
from rtx.autotune._opening_features import MLP, ROUTE
from rtx.autotune.core import Proposal, SearchHistory, evaluate_proposal
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.interactions import GroupedMutationSearch, mutation_groups
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.routing import make_flat_effort_autotuner
from rtx.autotune.store import JsonlTuningStore
from tests.test_ffn_opening import router
from tests.test_grouped_mutations import synthetic


def test_scope_and_contract():
    policy = AutotunePolicy.preset("balanced")
    with pytest.raises(ValueError, match="hierarchical_search"):
        replace(policy, hierarchical_search=1)
    new = replace(policy, hierarchical_search=True)
    assert new.evidence_contract() != policy.evidence_contract()
    assert new.evidence_contract() == replace(new, max_trials=64).evidence_contract()
    assert prior()[MLP][0] > 0


def test_representative_legality_and_coverage():
    a = router()
    c = a.initial_config
    cute = replace(c, metadata_backend="cute")
    invalid = replace(cute, segmented_quotas=False)
    assert a.rejection(invalid)
    front, later = representatives(
        a, [], [invalid, c, cute, replace(cute, metadata_threads=256)]
    )
    assert len(front) == 1 and not later
    assert backend(ROUTE, front[0].config) == backend(ROUTE, cute)


def test_reorder_protects_unseen_and_ignores_screen():
    a = router()
    base = a.initial_config
    other = replace(base, metadata_backend="cute")
    history = SearchHistory()
    for c, t, screen in [(base, 3.0, False), (base, 0.3, True), (other, 1.0, False)]:
        history.observations.append(
            SimpleNamespace(
                config=c,
                score=t,
                outcome=TrialOutcome("ok", t, metadata={"screen_only": screen}),
            )
        )
    x, y, z = (
        Proposal(base, "a"),
        Proposal(other, "b"),
        Proposal(base, "c", metadata={"backend_role": "representative"}),
    )
    assert reorder(ROUTE, [x, y, z], history) == [z, y, x]


def test_reverse_controls_require_real_gain_and_skip_seen():
    a = synthetic()
    a.rejection_fn = lambda c: None
    parent = evaluate_proposal(
        a, Proposal(a.initial_config, "initial"), session_id="s", sequence=0
    )
    h = SearchHistory([parent])
    group = GroupedMutationSearch(mutation_groups(a))
    (p,) = group.propose(a, h, Random(97), 1)
    winner = evaluate_proposal(a, p, session_id="s", sequence=1)
    h.observations.append(winner)
    controls = list(reverse(a, h, winner))
    assert len(controls) == 3
    assert {a.config_id(c.config) for c in controls} == set(
        p.metadata["without_axis"].values()
    )
    h.excluded_config_ids.add(a.config_id(controls[0].config))
    assert len(list(reverse(a, h, winner))) == 2
    winner.outcome.median_ms = 0.992
    assert not list(reverse(a, h, winner))


def test_estimates_condition_on_parent_and_workload():
    w = {"m": 8192}
    args = MLP, ("prequant", "prequant"), w, "tile"
    table = {list(keys(*args))[-1]: [16, 16, 0, 16, 16]}
    win, loss, joint = estimate(table, *args)
    assert win > 0.5 and loss < 0.5 and joint > 0.5
    assert estimate(table, MLP, ("onchip", "onchip"), w, "tile")[0] < 0.1
    assert estimate(table, MLP, args[1], {"m": 512}, "tile")[0] < 0.1


def test_extensive_only_with_stable_near_ties_and_no_improvement():
    rows = [
        SimpleNamespace(score=1.0, outcome=TrialOutcome("ok", 1.0)) for i in range(48)
    ]
    workload = {"m": 8192, "k": 512, "h": 1024}
    assert plateau(rows, workload)
    assert not plateau(rows[:32], workload)
    assert not plateau(rows, {**workload, "m": 1024})
    assert not plateau(rows, {**workload, "h": 128})
    rows[-1].score = 0.95
    assert not plateau(rows, workload)
    rows[-1].score = 1.0
    for row in rows[-14:]:
        row.outcome.metadata["screen_only"] = True
    assert not plateau(rows, workload)


def test_hierarchy_resumes_same_prefix(tmp_path):
    def run(leaf, trials):
        a = router()
        a.evaluator = lambda c: TrialOutcome(
            "ok", median_ms=1 if c.metadata_backend == "cute" else 2
        )
        store = JsonlTuningStore(tmp_path / leaf)
        policy = AutotunePolicy.preset(
            "balanced",
            max_trials=trials,
            max_seconds=120,
            confirmation_repeats=0,
            hierarchical_search=True,
        )
        tuner = make_flat_effort_autotuner(a, store, policy)
        report = _opening.apply(tuner, policy)
        assert report["backend_search"] and tuner.backend_search
        tuner.tune()
        return [(r["strategy"], r["config_id"]) for r in store.records(a.context)]

    full = run("full", 32)
    assert len(full) == 32
    assert run("split", 8) == full[:8]
    assert run("split", 16) == full[:16]
    assert run("split", 32) == full


def test_budget_guard_protects_pure_controls_before_pruning_hybrids():
    from rtx.autotune._hierarchy import affordable

    def cfg(gate, down):
        return SimpleNamespace(gate_backend=gate, down_backend=down)

    workload = {"m": 4096, "k": 1024}
    assert not affordable(
        cfg("cooperative_prequant", "producer_quantized"),
        180,
        SearchHistory(),
        {"m": 12288, "k": 2048},
    )
    hybrid = cfg("prequant", "onchip")
    cooperative = cfg("cooperative_prequant", "producer_quantized")
    history = SearchHistory()
    assert affordable(hybrid, 30, history, workload)
    assert not affordable(cooperative, 30, history, workload)
    assert affordable(cooperative, 180, history, workload)
    for backend_name, t in (("onchip", 4.0), ("prequant", 1.0)):
        c = cfg(backend_name, backend_name)
        history.observations.append(
            SimpleNamespace(config=c, score=t, outcome=TrialOutcome("ok", t))
        )
        assert affordable(c, 30, history, workload)
    assert not affordable(hybrid, 30, history, workload)
    assert affordable(hybrid, 180, history, workload)
    screen = history.observations[0].outcome.metadata
    screen.update(screen_only=True, incumbent_ms=1.0)
    assert affordable(hybrid, 30, history, workload)
    screen["sampling"] = {"collection": {"stationary": True}}
    assert not affordable(hybrid, 30, history, workload)
    screen["sampling"]["collection"]["stationary"] = False
    assert affordable(hybrid, 30, history, workload)


def test_mobile_uses_only_ordinary_portfolio(tmp_path, monkeypatch):
    a = router()
    a.context = replace(
        a.context,
        device={
            **a.context.device,
            "name": "NVIDIA GeForce RTX 5060 Laptop GPU",
            "multiprocessor_count": 26,
        },
    )
    policy = AutotunePolicy.preset("balanced", hierarchical_search=True)
    store = JsonlTuningStore(tmp_path)
    tuner = make_flat_effort_autotuner(a, store, policy)
    monkeypatch.setattr(
        _opening, "_artifact", lambda: pytest.fail("5090 prior on mobile")
    )
    plan = _opening.apply(tuner, policy)
    assert plan["backend_search"] and "selected" not in plan
    assert all(a.rejection(p.config) is None for p in tuner.coverage_proposals)


def test_ignores_explicit_custom_portfolio(tmp_path):
    policy = AutotunePolicy.preset(
        "balanced", hierarchical_search=True, grouped_mutations=False
    )
    tuner = make_flat_effort_autotuner(router(), JsonlTuningStore(tmp_path), policy)
    before = tuner.coverage_proposals
    assert _opening.apply(tuner, policy) is None
    assert not tuner.backend_search and tuner.coverage_proposals == before
