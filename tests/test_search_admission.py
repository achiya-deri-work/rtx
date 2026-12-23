from dataclasses import replace
from types import SimpleNamespace

from rtx.autotune.effort import AutotunePolicy, make_effort_autotuner
from rtx.autotune.orchestrator import _admission_stop
from rtx.autotune.store import InMemoryTuningStore
from rtx.autotune.winners import RuntimeWinnerKey, nearby_winner, save_runtime_winner
from rtx.kernels.mxfp8 import MXFP8Problem
from tests.test_autotune_coverage import Config, adapter


def trial(score, cold=4.0, warm=0.8):
    return SimpleNamespace(
        elapsed_s=cold,
        score=score,
        outcome=SimpleNamespace(timing_eligible=True),
        metadata={"confirmation": {"elapsed_s": warm, "repeats": 1}},
    )


def test_reserve_uses_observed_costs():
    rows = [trial(6), trial(1)]
    assert _admission_stop(rows[:1], 5, 2, 0.01, 3, adaptive=False) is None
    assert (
        _admission_stop(rows, 8, 2, 0.01, 3, adaptive=False)
        == "predicted_confirmation_cost"
    )
    assert _admission_stop(rows, 9, 2, 0.01, 3, adaptive=False) is None
    assert (
        _admission_stop(rows, 12, 4, 0.01, 3, adaptive=True)
        == "predicted_confirmation_cost"
    )


def test_expert_portfolio_reserves_for_cold_switch_after_cheap_reuse():
    rows = [trial(1, 3.27, .1), trial(.55, 2.99, .1), trial(.8, .72, .1)]
    args = (6.5, 2, .01, 3)
    assert _admission_stop(rows, *args, adaptive=False) is None
    assert _admission_stop(rows[:1], *args, adaptive=False, expert_portfolio=True) is None
    assert (
        _admission_stop(rows, *args, adaptive=False, expert_portfolio=True)
        == "predicted_confirmation_cost"
    )
    assert _admission_stop(rows, 12, 2, .01, 3, adaptive=True, expert_portfolio=True) is None


def test_plateau_only_after_structural_trials():
    rows = [trial(1)] * 8
    assert _admission_stop(rows, 12, 2, 0.01, 3, adaptive=False) is None
    assert _admission_stop(rows, 12, 2, 0.01, 3, adaptive=True) == "diminishing_returns"
    assert _admission_stop(rows + [trial(0.95)], 12, 2, 0.01, 3, adaptive=True) is None
    assert _admission_stop(rows, 30, 2, 0.01, 3, adaptive=True) is None


def test_nearby_context_is_only_a_fresh_proposal(tmp_path):
    target = RuntimeWinnerKey("mlp", MXFP8Problem(2048, 512, 512), "hot", "sm", 2)
    other = replace(target, problem=replace(target.problem, m=4096))
    save_runtime_winner(
        other, {"a": 2, "b": 2}, config_id="candidate", median_ms=0.00001, root=tmp_path
    )
    a = adapter()
    assert (
        nearby_winner(replace(target, variant="other"), tmp_path, a.deserialize) is None
    )
    assert (
        nearby_winner(replace(target, device_id="other"), tmp_path, a.deserialize)
        is None
    )
    assert nearby_winner(target, tmp_path, a.deserialize) == Config(2, 2)
    store = InMemoryTuningStore()
    p = AutotunePolicy.preset("quick", max_trials=4, confirmation_repeats=0)
    tuner = make_effort_autotuner(a, store, p)
    tuner.nearby_seed = lambda: nearby_winner(target, tmp_path, a.deserialize)
    tuner.tune()
    hints = [r for r in store.records(a.context) if r["strategy"] == "nearby_shape"]
    assert len(hints) == 1 and hints[0]["outcome"]["median_ms"] == 0.2
    resumed = make_effort_autotuner(a, store, replace(p, max_trials=5))
    resumed.nearby_seed = lambda: 1 / 0
    resumed.tune()


def test_flat_wide_expert_transport_first():
    from rtx.autotune.routing import flat_geometry_opening, make_routing_adapter

    a = make_routing_adapter(25600, 100, 4, None, device={"multiprocessor_count": 170})
    assert flat_geometry_opening(a)[0].metadata["contrast"] == "parallel_native_warp"


def test_long_reduction_tries_fragment_ownership_in_first_slot():
    from rtx.autotune.moe import make_moe_adapter, make_moe_tuner

    a = make_moe_adapter(
        (30720, 768, 60, 2048, 4, 256),
        None,
        device={"capability": [12, 0], "multiprocessor_count": 170},
    )
    tuner = make_moe_tuner(
        a, InMemoryTuningStore(), AutotunePolicy.preset("quick", allow_bf16_dw=False)
    )
    first = tuner.coverage_proposals[0].config
    assert first.prepared.down_dw_engine == "persistent"
    assert first.prepared.forward_glu_engine == "fragment_packed"
    assert a.rejection(first) is None


def test_dense_expansion_uses_pingpong_before_store_variants(monkeypatch):
    from rtx.autotune.mlp import make_mlp_tuner, mlp_structural_seeds
    from tests.test_mlp_moe_seed_coverage import _adapter

    adapter, _ = _adapter(monkeypatch, (8192, 1024, 2816, 1024), prepared=False)
    device = dict(adapter.context.device, capability=[12, 0])
    adapter = replace(adapter, context=replace(adapter.context, device=device))
    seeds = mlp_structural_seeds(adapter, "mxfp8", "train")
    tuner = make_mlp_tuner(
        adapter,
        InMemoryTuningStore(),
        AutotunePolicy.preset("quick", allow_bf16_dw=False),
        candidates=seeds,
    )
    first = tuner.coverage_proposals[0].config
    assert first.down_gemm.mma_schedule == "pingpong"
    assert adapter.rejection(first) is None
