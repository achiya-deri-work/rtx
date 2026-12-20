"""Opt-in graph timing is part of the selection and measurement identity."""

import json
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import rtx
from rtx._mlp_autotune import _runtime_variant
from rtx.fp8 import _fwd_measurement_variant
from rtx.fp8_bwd import _allow_legacy_bwd, _bwd_measurement_variant


def test_measurement_evidence_and_runtime_partitions():
    policy = rtx.AutotunePolicy.preset("quick")
    forward = replace(policy, forward_measurement_mode="cuda_graph")
    both = replace(forward, backward_measurement_mode="cuda_graph")
    assert both.for_pass(False) == forward
    assert not _allow_legacy_bwd("cache", both)
    assert _allow_legacy_bwd("cache", forward)
    assert not _allow_legacy_bwd("balanced", both)
    assert forward.for_pass(True) == policy
    assert (
        _fwd_measurement_variant(forward)
        != _fwd_measurement_variant(policy)
        == "default"
    )
    assert _bwd_measurement_variant(forward) == _bwd_measurement_variant(policy)
    assert forward.evidence_contract() != policy.evidence_contract()
    assert (
        both.for_pass(True).evidence_contract()
        == replace(policy, backward_measurement_mode="cuda_graph").evidence_contract()
    )
    with pytest.raises(ValueError, match="forward_measurement_mode"):
        replace(policy, forward_measurement_mode="invalid")


@pytest.mark.parametrize("backend", ["mxfp8", "nvfp4"])
def test_shared_runtime_graph_scope(backend):
    def layer(**kwargs):
        return rtx.BalancedMoE(
            128,
            8,
            128,
            top_k=2,
            shared_hidden_features=256,
            shared_backward_state="mxfp8",
            backend=backend,
            autotune="quick",
            **kwargs,
        )

    direct = layer()
    graph = layer(shared_measurement_mode="outer_capture")
    assert direct._expert_spec == graph._expert_spec
    legacy = json.loads(direct._shared_spec)
    spec = json.loads(graph._shared_spec)
    assert spec.pop("measurement_mode") == "outer_capture"
    assert spec == legacy
    args = (128, "silu", True, spec["initial"], False)
    modes = ("selected_direct", "outer_capture")
    keys = [
        _runtime_variant(*args, measurement_mode=m, backward_state="mxfp8")
        for m in modes
    ]
    assert keys[0] != keys[1]
    assert keys[0] == _runtime_variant(*args, backward_state="mxfp8")
    with pytest.raises(ValueError, match="first-hit timing"):
        layer(shared_measurement_mode="private_replay")


def test_graph_fused_miss_never_borrows_legacy_winner():
    from rtx.fp8 import _resolve_fwd_config
    from rtx.kernels.mxfp8 import DEFAULT_MXFP8_FWD_CONFIG

    x = torch.empty((128, 128), dtype=torch.bfloat16)
    with (
        patch("rtx.autotune.winners.runtime_winner_key") as key,
        patch("rtx.autotune.winners.load_runtime_winner", return_value=None),
        patch("rtx.autotune.load_cached_mxfp8_fwd_config") as legacy,
    ):
        policy = rtx.AutotunePolicy.preset(
            "quick", forward_measurement_mode="cuda_graph"
        )
        cfg = _resolve_fwd_config(
            x, x, config=None, autotune="cache", tuning_policy=policy, cache_dir=None
        )
        assert cfg == DEFAULT_MXFP8_FWD_CONFIG
        legacy.assert_not_called()
        assert key.call_args.kwargs["variant"] == _fwd_measurement_variant(policy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120")
@pytest.mark.parametrize("kind", ["fused", "materialized"])
def test_graph_forward_evaluator(kind):
    from rtx.autotune.legacy import MXFP8ForwardEvaluator
    from rtx.fp8 import DEFAULT_MXFP8_FWD_CONFIG, DEFAULT_MXFP8_PREQUANT_CONFIG
    from rtx.prequant_autotune import MXFP8PrequantEvaluator

    torch.manual_seed(419)
    x, w = [
        torch.randn(256, 256, dtype=torch.bfloat16, device="cuda") for _ in range(2)
    ]
    cls, cfg = (
        (MXFP8ForwardEvaluator, DEFAULT_MXFP8_FWD_CONFIG)
        if kind == "fused"
        else (MXFP8PrequantEvaluator, DEFAULT_MXFP8_PREQUANT_CONFIG)
    )
    policy = rtx.AutotunePolicy.preset("quick", samples=3, calls_per_sample=3)
    outcome = cls(x, w, policy.coordinate(), measurement_mode="cuda_graph")(cfg)
    assert outcome.status == "ok", outcome
    assert outcome.metadata["measurement_mode"] == "cuda_graph"
    assert outcome.metadata["captured_steps_per_replay"] == 3
    assert len(outcome.timings_ms) == 3 and min(outcome.timings_ms) > 0
