from dataclasses import replace

import pytest
import torch

from benchmarks.search_holdout import check_trial_match
from rtx.autotune import mlp
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.runtime_coordinates import runtime_schedule_adapter
from rtx.autotune.store import InMemoryTuningStore


def fixture(monkeypatch, shape, state="recompute", sms=170):
    m, k, h = shape
    monkeypatch.setattr(mlp, "_validate", lambda *args: None)
    monkeypatch.setattr(
        mlp,
        "_mlp_hardware",
        lambda _: {
            "capability": [12, 0],
            "multiprocessor_count": sms,
            "shared_memory_per_block_optin": 101376,
        },
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    x, g, d = (
        torch.empty(size, device="meta", dtype=torch.bfloat16)
        for size in ((m, k), (2 * h, k), (k, h))
    )
    adapter = mlp.make_mlp_adapter(
        x, g, d, backward_state=state, _reference_cache={"values": (x, None)}
    )
    return runtime_schedule_adapter(adapter)


def make(a, store, effort):
    policy = AutotunePolicy.preset(
        effort,
        allow_bf16_dw=False,
        confirmation_repeats=0,
        structural_proposals=64,
        max_seconds=120,
        finalist_rounds=0,
    )
    return mlp.make_mlp_tuner(
        a, store, policy, candidates=mlp.mlp_structural_seeds(a, "mxfp8", "train")
    )


@pytest.mark.parametrize(
    "shape,state", [((3072, 512, 1024), "mxfp8"), ((6144, 768, 128), "recompute")]
)
def test_progressive_training_opening(monkeypatch, shape, state):
    a = fixture(monkeypatch, shape, state)
    calls = []

    def run(c):
        calls.append(c)
        return TrialOutcome("ok", median_ms=1.0, timings_ms=[1.0] * 3)

    a.evaluator = run
    store = InMemoryTuningStore()
    first = make(a, store, "quick")
    first.tune()
    assert len(calls) == 8 and calls[0] == a.initial_config
    if state == "mxfp8":
        assert calls[1].down_gemm.mma_schedule == "pingpong"
        assert calls[1].saved_reblock and calls[1].saved_gate_quant
        assert any(c.down_gemm.mma_schedule == "interleaved" for c in calls[2:5])
    else:
        parent, child = calls[1:3]
        assert (
            parent.gate_backward.dw.split_reduction == 8 and not parent.backward_overlap
        )
        assert child == replace(
            parent,
            backward_overlap=True,
            down_gemm=replace(
                parent.down_gemm, scale_load_vec=2, scale_recycle="staged"
            ),
        )
        assert any(c.down_gemm.mma_schedule == "pingpong" for c in calls[3:7])
    second = make(a, store, "balanced")
    assert first.checkpoint_key == second.checkpoint_key
    second.tune()
    assert len(calls) == len({a.config_id(c) for c in calls}) == 16
    for c in calls:
        assert a.rejection(c) is None
        assert a.config_id(a.deserialize(a.serialize(c))) == a.config_id(c)


def test_narrow_exclusions(monkeypatch):
    a = fixture(monkeypatch, (6144, 768, 128), sms=32)
    proposals = make(a, InMemoryTuningStore(), "quick").coverage_proposals
    assert not any(
        p.metadata.get("opening_family") == "narrow_overlap" for p in proposals
    )
    assert mlp._narrow_training_opening(a, proposals) == proposals
    a = fixture(monkeypatch, (6144, 768, 128))
    a.rejection_fn = lambda c: (
        ("test", "reject overlap") if c.backward_overlap else None
    )
    assert mlp._narrow_training_opening(a, proposals) == proposals


def test_matched_trial_count():
    arm = {"fixed_trials": 2, "records": [{"at": 1}, {"at": 3}], "seconds": 3}
    check_trial_match([arm, arm])
    for other in (
        dict(arm, fixed_trials=1),
        dict(arm, seconds=2),
        dict(arm, records=[]),
    ):
        with pytest.raises(ValueError):
            check_trial_match([arm, other])


def test_routing_guard_preserves_order_and_bounded_prefix():
    from benchmarks.search_ranker import protected_prefix

    assert protected_prefix([0.95, 0.99, 0.96, 0.1]) == 1
    assert protected_prefix([0.95, 0.89, 0.96, 0.1]) == 3
    assert protected_prefix([0.95, 0.12]) == 2
    assert protected_prefix([]) == 0
