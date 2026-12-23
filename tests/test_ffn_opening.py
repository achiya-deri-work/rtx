"""Check the installed proposal policy, using real adapters without a CUDA device."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from rtx.autotune import _opening
from rtx.autotune._opening_features import EXPERT, MLP, ROUTE
from rtx.autotune._routing_guard import guard, incumbent, preserve_transport
from rtx.autotune.core import Proposal
from rtx.autotune.deployment_qualification import DeploymentQualificationError
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.routing import make_routing_adapter

POLICY = AutotunePolicy.preset("balanced", allow_bf16_dw=False, finalist_rounds=2)
DEVICE = {
    "name": "NVIDIA GeForce RTX 5090",
    "multiprocessor_count": 170,
    "total_memory": 32 << 30,
    "capability": [12, 0],
}


def router():
    return make_routing_adapter(
        13824, 32, 4, None, device=DEVICE, tags={"workload": {"real_tokens": 13824}}
    )


def test_bundle_and_scope():
    model = _opening._artifact()
    assert model["schema"] == 1 and set(model["model"]["rank"]) == {ROUTE, MLP, EXPERT}
    assert model["rules"] and not any(r["board"] for r in model["rules"])
    ctx = router().context
    assert _opening.supported(ctx, POLICY)
    for overrides in (
        {"search_schedule": "legacy"},
        {"max_trials": 8},
        {"prior_artifact": "mine"},
        {"candidate_mix": "legacy"},
        {"region_coverage": False},
        {"grouped_mutations": False},
        {"initial_neighborhood_trials": 2},
        {"ranked_opening_trials": 1, "predictor_artifact": "mine"},
    ):
        assert not _opening.supported(ctx, replace(POLICY, **overrides))
    assert not _opening.supported(
        replace(ctx, tags={"workload": {"real_tokens": 13823}}), POLICY
    )
    for field, value in (
        ("name", "NVIDIA GeForce RTX 5070 Laptop GPU"),
        ("capability", [10, 0]),
        ("multiprocessor_count", 169),
    ):
        assert not _opening.supported(
            replace(ctx, device={**DEVICE, field: value}), POLICY
        )
    dense = replace(
        ctx,
        family=MLP,
        workload={
            "precision": "mxfp8",
            "activation": "silu",
            "silu_math": "division",
            "phase": "train",
            "k": 512,
            "h": 1024,
            "o": 512,
        },
    )
    for state in ("mxfp8", "recompute"):
        assert _opening.supported(
            replace(dense, workload={**dense.workload, "backward_state": state}), POLICY
        )
    for k, v in (
        ("h", 128),
        ("o", 1024),
        ("precision", "bf16"),
        ("activation", "situ"),
        ("phase", "forward"),
        ("backward_state", "saved"),
    ):
        assert not _opening.supported(
            replace(dense, workload={**dense.workload, k: v}), POLICY
        )
    moe = replace(
        ctx,
        family=EXPERT,
        workload={"phase": "train", "experts": 32, "top_k": 4},
        tags={"batch_contract": {"layout": "regular", "sequences": 1}},
    )
    assert _opening.supported(moe, POLICY)
    assert not _opening.supported(moe, replace(POLICY, allow_saved_moe=True))
    assert not _opening.supported(replace(moe, tags={}), POLICY)


def test_order_and_resume_identity(monkeypatch):
    a = router()
    controls = tuple(
        Proposal(replace(a.initial_config, flat_column_shards_forward=i), "control")
        for i in (4, 8, 16)
    )

    def make():
        return SimpleNamespace(
            adapter=a,
            coverage_proposals=controls,
            checkpoint_key="previous",
            resume=False,
        )

    x, y = make(), make()
    for t in (x, y):
        report = _opening.apply(t, POLICY)
        assert report["legal"] >= len(t.coverage_proposals) > 3
        assert len(t.coverage_proposals) <= 10 and t.coverage_proposals[:3] == controls
        assert all(a.rejection(p.config) is None for p in t.coverage_proposals)
    assert x.checkpoint_key == y.checkpoint_key != "previous"
    assert x.coverage_proposals == y.coverage_proposals

    def resumed(key):
        t = make()
        t.resume = True
        t.store = SimpleNamespace(
            records=lambda ctx: [{"metadata": {"search_checkpoint": {"key": key}}}]
        )
        return t

    assert _opening.apply(resumed("previous"), POLICY) is None
    assert _opening.apply(resumed(None), replace(POLICY, max_trials=8)) is None
    extended = resumed(x.checkpoint_key)
    _opening.apply(extended, replace(POLICY, max_trials=8))
    assert extended.checkpoint_key == x.checkpoint_key

    def missing():
        raise FileNotFoundError("absent")

    monkeypatch.setattr(_opening, "_artifact", missing)
    t = make()
    with pytest.warns(RuntimeWarning, match="ordinary search"):
        assert _opening.apply(t, POLICY) is None
    assert t.coverage_proposals == controls and t.checkpoint_key == "previous"


def test_large_dense_starts_with_legal_control_and_keeps_original_baseline(
    monkeypatch, tmp_path
):
    from rtx.autotune.mlp import make_mlp_tuner, mlp_structural_seeds
    from rtx.autotune.runtime_coordinates import runtime_schedule_adapter
    from rtx.autotune.store import ResidualTuningStore
    from tests.test_mlp_moe_seed_coverage import _adapter

    a, _ = _adapter(monkeypatch, (18432, 2048, 7424, 2048), prepared=False)
    a = runtime_schedule_adapter(replace(a, context=replace(a.context, device=DEVICE)))
    a = replace(
        a,
        context=replace(
            a.context, tags={**a.context.tags, "dense_structural_proposals": 64}
        ),
    )
    t = make_mlp_tuner(
        a,
        ResidualTuningStore(tmp_path),
        POLICY,
        candidates=mlp_structural_seeds(a, "mxfp8", "train"),
    )
    original = a.initial_config
    first = t.coverage_proposals[0].config
    report = _opening.apply(t, POLICY)
    assert report["initial"] == a.config_id(first)
    assert (
        t.adapter.initial_config == first != original and a.initial_config == original
    )
    assert all(
        p.config != first and not a.rejection(p.config) for p in t.coverage_proposals
    )


def test_measured_reference_ignores_unstable_and_noncontrols():
    a = router()
    seeds = [
        a.initial_config,
        *[replace(a.initial_config, flat_column_shards_forward=i) for i in (8, 16, 32)],
    ]
    rows = [
        {
            "config_id": a.config_id(c),
            "config": a.serialize(c),
            "outcome": TrialOutcome("ok", t).as_dict(),
        }
        for c, t in zip(seeds, (3.0, 2.0, 1.0, 0.5), strict=True)
    ]
    rows[2]["outcome"]["metadata"] = {"sampling": {"collection": {"stationary": False}}}
    assert incumbent(a, seeds[:3], rows) == seeds[1]


@pytest.mark.parametrize(
    "mode", ["same", "repair", "still_changed", "unstable", "invalid", "slower"]
)
def test_assignment_guard(mode):
    a = router()
    seed = a.initial_config
    proposal = replace(
        seed,
        flat_column_shards_forward=32,
        flat_row_backend="warp",
        metadata_backend="cute",
    )
    repaired = preserve_transport(seed, proposal)
    assert repaired != seed and repaired.metadata_backend == "cute"
    calls = []

    def evaluate(c):
        calls.append(c)
        assert c in (seed, repaired)
        if mode == "invalid" and c == seed:
            return TrialOutcome("correctness_error", error="bad")
        o = TrialOutcome("ok", 2.0 if c == seed else 3.0 if mode == "slower" else 1.0)
        if mode == "unstable":
            o.metadata = {"sampling": {"collection": {"stationary": False}}}
        return o

    def changes(reference, c):
        assert reference == seed
        return [0, int(mode != "same" and (mode == "still_changed" or c == proposal))]

    evaluator = SimpleNamespace(evaluate=evaluate, assignment_changes=changes)
    result = SimpleNamespace(
        config=proposal,
        median_ms=0.1,
        elapsed_s=1.0,
        winner_decision={"reason": "search"},
        tuning_evidence={"attempted_trials": 13},
    )
    if mode == "invalid":
        with pytest.raises(DeploymentQualificationError):
            guard(result, seed, a, evaluator)
        return
    guard(result, seed, a, evaluator)
    assert result.tuning_evidence["attempted_trials"] == 13
    assert result.winner_decision["assignment_guard"]["changes"] == changes(
        seed, proposal
    )
    if mode == "same":
        assert result.config == proposal and not calls
    elif mode == "repair":
        assert result.config == repaired and result.median_ms == 1.0
        assert calls == [seed, repaired, repaired, seed] * 2
        assert result.winner_decision["config_id"] == a.config_id(repaired)
    elif mode == "unstable":
        assert result.config == seed and result.tuning_evidence["timing_fallback"]
    else:
        assert result.config == seed and result.median_ms == 2.0


def test_initial_compile_failure_uses_an_in_budget_ordinary_seed():
    from rtx.autotune.core import TuningBudget
    from rtx.autotune.orchestrator import AutotuneOrchestrator, SequentialScheduler
    from rtx.autotune.store import InMemoryTuningStore
    from rtx.autotune.strategies import RandomSearch
    from tests.test_autotune_coverage import Config, adapter

    base = adapter()
    fast = Config(a=1)

    def evaluate(c):
        if c == fast:
            return TrialOutcome("compile_error", error="synthetic rejection")
        return TrialOutcome("ok", median_ms=2.0)

    a = replace(base, initial_config=fast, evaluator=evaluate)
    store = InMemoryTuningStore()
    t = AutotuneOrchestrator(
        a,
        store,
        [RandomSearch()],
        SequentialScheduler((("random", None),)),
        TuningBudget(2, 30),
    )
    t.initial_fallback = base.initial_config
    result = t.tune()
    assert result.config == base.initial_config
    assert [r["outcome"]["status"] for r in store.records(a.context)] == [
        "compile_error",
        "ok",
    ]


def test_integrated_report_is_replayable():
    import json
    from pathlib import Path

    from benchmarks.quality_integrated import PAIR, summarize
    from benchmarks.quality_release import checks, timing

    root = Path(__file__).parents[1]
    d = json.loads((root / "docs/autotuning_integrated.json").read_text())
    assert d["all"] == summarize(d["rows"])
    assert d["all"]["valid"] == len(d["rows"]) == 12
    for r in d["rows"]:
        assert r["checks"]["quality"] == checks(r, "quality")
        stats = timing(r["blocks"], arms=PAIR)
        assert all(r["stats"][k] == v for k, v in stats.items())
        if not r["stats"]["same_affinity"]:
            assert r["pinned"]["checks"]["valid"]
        if max(stats["ratios"]) / min(stats["ratios"]) > 1.02:
            assert r["repeat"]["checks"]["valid"]
        for k in ("pinned", "repeat"):
            if k in r:
                assert timing(r[k]["blocks"], arms=PAIR) == r[k]["timing"]
        for arm in PAIR:
            winners = r["cold"][arm]["winners"]
            assert {k: v["id"] for k, v in winners.items()} == r["arms"][arm][
                "resolved"
            ]
            assert all(0 < w["eligible"] <= w["trials"] <= 16 for w in winners.values())
    guard = d["rows"][10]["cold"]["quality"]["winners"][ROUTE]
    assert (
        guard["guard_changes"] == [5, 0]
        and guard["decision"] == "transport_requalified"
    )
