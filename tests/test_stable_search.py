from types import SimpleNamespace

import pytest

from rtx.autotune._stable import parents, proposal_rng
from rtx.autotune.core import Proposal, SearchHistory, evaluate_proposal
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.paired_promotion import promote
from rtx.autotune.store import JsonlTuningStore
from tests.test_autotune_coverage import Config, adapter


def test_bands_are_anchored_to_fastest_without_chaining_or_screens():
    def row(t, screen=False):
        return SimpleNamespace(
            score=t, outcome=TrialOutcome("ok", t, metadata={"screen_only": screen})
        )

    rows = [row(1.02), row(1.01), row(1.0), row(0.1, True)]
    assert parents(rows) == [rows[1], rows[2], rows[0]]
    rows[1].score = 0.999
    assert parents(rows) == [rows[1], rows[2], rows[0]]
    rows[2].score = 0.95
    assert parents(rows)[0] is rows[2]


def test_stream_isolated_across_arms_and_calls():
    state = SimpleNamespace(proposal_calls=3)

    def draw(name):
        return proposal_rng(41, name, state).getrandbits(64)

    expected = draw("random")
    assert expected != draw("grouped_mutation")
    assert expected == draw("random")
    state.proposal_calls += 1
    assert expected != draw("random")


@pytest.mark.parametrize(
    "early,late,expected,stable",
    [
        ((1.004, 1.004), (1.0, 1.0), 1, True),
        ((1.004, 1.004), (1.0, 1.0), 2, False),
        ((1.008, 1.0), (1.0, 1.0), 2, True),
        ((2.001, 1.8), (2.0, 1.8), 0, True),
        ((2.001, 1.8), (1.999, 1.8), 2, True),
    ],
)
def test_tie_requires_all_legs_and_both_passes(tmp_path, early, late, expected, stable):
    a = adapter()
    configs = [Config(a=i) for i in range(3)]
    h = SearchHistory(
        [
            evaluate_proposal(a, Proposal(c, "test"), session_id="s", sequence=i)
            for i, c in enumerate(configs)
        ],
        a.context.identifier,
    )
    times = [iter(pair) for pair in ((2.0, 2.0), early, late)]
    a.evaluator = lambda c: TrialOutcome("ok", median_ms=next(times[c.a]))
    store = JsonlTuningStore(tmp_path)

    def decide():
        return promote(a, store, h, "s", rounds=2, margin=0.005, stable=stable)

    result = decide()
    assert result["config_id"] == a.config_id(configs[expected])
    assert ("equivalent_challengers" in result) == stable
    assert decide()["reused"]


def test_challengers_keep_raw_best_and_early_control_only_if_competitive():
    from rtx.autotune._stable import challengers

    scores = {"initial": 0.98, "early": 1.014, "later": 1.002, "best": 1.0}
    assert challengers(scores, "initial") == ["best", "early"]
    scores["early"] = 1.016
    assert challengers(scores, "initial") == ["best", "later"]
    assert challengers({"initial": 1.0, "later": 0.999}, "initial") == ["later"]


def test_retain_competitive_anchor_in_bounded_cache(monkeypatch):
    import torch

    from rtx.autotune.interleaved import remember_candidate

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 << 30, 10 << 30))
    cache = {}
    plan = SimpleNamespace(stream=SimpleNamespace(device=0))
    for i, ms in enumerate([3.0, 1.012, 1.003, 1.0, 0.999]):
        ref = TrialOutcome("ok", ms)
        row = SimpleNamespace(config_id=i, outcome=ref, score=ms)
        remember_candidate(cache, row, [plan], ref, 0, stable=True)
        assert len(cache) <= 3
    assert set(cache) == {0, 1, 4}


def test_mirror_diagnostic_removes_shared_drift():
    from benchmarks.quality_replay import block_order
    from benchmarks.search_stability import ARMS, matched_positions

    blocks = []
    for i in range(4):
        order = block_order(ARMS, i)
        times = [
            (1.05 if arm == "current" else 1.0) * (1 + i / 10) * (1 + j**2 / 100)
            for j, arm in enumerate(order)
        ]
        blocks.append({"order": order, "ms": times})
    assert matched_positions(blocks)["ratio"] == pytest.approx(1.05)
    blocks[1] = blocks[0]
    with pytest.raises(ValueError, match="mirrored"):
        matched_positions(blocks)


def test_common_budget_and_duplicate_cold_search_guards():
    from benchmarks.search_stability import compare, overlap

    assert overlap("abcde", "abd") == {"prefix": 2, "budget": 3, "shared": 2}
    with pytest.raises(ValueError, match="independent"):
        compare([{"first_observation": "duplicate"}] * 2)


@pytest.mark.parametrize(
    "m,state,enabled",
    [(7680, "mxfp8", True), (7712, "mxfp8", False), (7680, "recompute", False)],
)
def test_proposals_only_cover_eligible_saved_paths(
    monkeypatch, tmp_path, m, state, enabled
):
    from dataclasses import replace

    from rtx.autotune import _opening, mlp
    from rtx.autotune.runtime_coordinates import runtime_schedule_adapter
    from rtx.autotune.store import ResidualTuningStore
    from tests.test_ffn_opening import DEVICE, POLICY
    from tests.test_shared_vector_pack import adapter_for, fake_device

    fake_device(monkeypatch)
    a = adapter_for(m, 1024, 2944, state)
    a = runtime_schedule_adapter(replace(a, context=replace(a.context, device=DEVICE)))
    policy = replace(POLICY, hierarchical_search=True)
    t = mlp.make_mlp_tuner(
        a,
        ResidualTuningStore(tmp_path),
        policy,
        candidates=mlp.mlp_structural_seeds(a, "mxfp8", "train"),
    )
    _opening.apply(t, policy)
    assert t.backend_search
    controls = [
        p
        for p in t.coverage_proposals
        if str(p.metadata.get("probe")).startswith("saved_")
    ]
    if not enabled:
        assert not controls
        return
    assert [p.metadata["probe"] for p in controls] == [
        "saved_pack_direct",
        "saved_direct",
        "saved_pack",
    ]
    assert all(a.rejection(p.config) is None for p in controls)
    assert all(
        a.config_id(p.config) == a.config_id(a.deserialize(a.serialize(p.config)))
        for p in controls
    )
    assert len({p.parent_config_id for p in controls}) == 1
    assert controls[0].config.saved_vector_pack == "both"
    assert controls[0].config.gate_backward.dw.split_reduction == 1


@pytest.mark.parametrize(
    "family,state,eligible",
    [
        ("mxfp8_recompute_mlp", "mxfp8", True),
        ("mxfp8_recompute_mlp", "recompute", False),
        ("mxfp8_balanced_experts", "mxfp8", False),
        ("balanced_routing", None, False),
    ],
)
def test_early_reference_scope(family, state, eligible):
    from rtx.autotune._stable import early_reference

    ctx = SimpleNamespace(family=family, workload={"backward_state": state})
    assert early_reference(ctx) is eligible
