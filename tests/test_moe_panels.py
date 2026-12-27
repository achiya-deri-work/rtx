"""Correctness, policy and memory contracts for saved MXFP8 expert panels."""

import json
from dataclasses import replace

import pytest
import torch

from rtx._moe_execution import plan
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.moe import (
    make_moe_adapter,
    make_moe_tuner,
    panel_candidates,
    panel_saved_bytes,
    rejection,
)
from rtx.autotune.store import InMemoryTuningStore
from rtx.moe import DEFAULT_MOE_CONFIG, MXFP8MoEConfig, _config_key

SHAPES = [(4096, 512, 32, 512, 4, 128), (30720, 768, 60, 2048, 4, 256), (25600, 1024, 100, 1024, 4, 256)]


def _panel_adapter(shape, budget):
    return make_moe_adapter(
        shape, None, tags={"saved_expert_trial": "mx_and_blas", "panel_saved_limit": budget}
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_panel_eligibility_and_storage(shape):
    cfg = next(panel_candidates(shape))
    assert cfg.training_state == "saved_product" and cfg.save_expert_output
    assert MXFP8MoEConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    assert "backward_panels" not in DEFAULT_MOE_CONFIG.to_dict()
    assert rejection(cfg, shape) is None
    assert make_moe_adapter(shape, None).rejection(cfg)
    limit = panel_saved_bytes(shape)
    assert _panel_adapter(shape, limit - 1).rejection(cfg)
    assert _panel_adapter(shape, limit).rejection(cfg) is None
    builder, _, _, layout, outputs = plan(json.dumps((shape, _config_key(cfg), "product_forward")))
    assert all(layout[i][2] < 0 for i in outputs[1:])
    assert (
        sum(
            torch.empty(builder.buffers[i].shape, device="meta", dtype=builder.buffers[i].dtype).nbytes
            for i in outputs[1:]
        )
        == limit
    )
    bwd, *_ = plan(json.dumps((shape, _config_key(cfg), "product_backward")))
    assert sum(step[1] == "compile_route_panels" for step in bwd.steps) == 1
    assert sum(step[1] == "compile_backward_groups" for step in bwd.steps) == 1


def test_proposals_and_terminal_dw_keep_separate_storage():
    shape = SHAPES[0]
    policy = AutotunePolicy.preset(
        "quick", allow_saved_moe=True, max_extra_saved_bytes=panel_saved_bytes(shape)
    )
    adapter = _panel_adapter(shape, policy.max_extra_saved_bytes)
    tuner = make_moe_tuner(adapter, InMemoryTuningStore(), policy)
    winner = next(p.config for p in tuner.coverage_proposals if p.config.backward_panels)
    contender = tuner.final_proposal(winner).config
    assert contender.training_state == "saved_bf16_dw"
    assert not contender.save_expert_output and contender.backward_panels is None
    assert adapter.rejection(contender) is None
    forward = make_moe_adapter(shape, None, initial=winner, phase="forward").initial_config
    assert not forward.backward_panels and forward.training_state == "recompute"


def test_no_partial_panel_or_group():
    shape = SHAPES[0]
    cfg = next(panel_candidates(shape))
    for changed in [(4095, *shape[1:]), (2048, 512, 32, 512, 8, 128), (4088, 512, 32, 511, 4, 128)]:
        assert not list(panel_candidates(changed))
        assert rejection(cfg, changed)
    assert rejection(replace(cfg, backward_panels=(128, 3)), shape)
    with pytest.raises(ValueError, match="panels"):
        replace(cfg, backward_panels=(39, 1))


def test_training_proposes_complete_down_projection(monkeypatch):
    from rtx.autotune.mlp import make_mlp_tuner
    from tests.test_mlp_moe_seed_coverage import _adapter

    adapter, seeds = _adapter(monkeypatch, (4096, 512, 512, 512))
    tuner = make_mlp_tuner(
        adapter, InMemoryTuningStore(), AutotunePolicy.preset("thorough"), candidates=seeds
    )
    base = adapter.initial_config
    proposal = tuner.paired_proposal(base)
    assert adapter.rejection(proposal.config) is None
    assert proposal.config.down_backend == "prequant"
    assert proposal.config.down_quant.load_bits == 128
    assert (
        replace(
            proposal.config,
            down_backend=base.down_backend,
            down_gemm=base.down_gemm,
            down_quant=base.down_quant,
        )
        == base
    )
    assert proposal.parent_config_id == adapter.config_id(base)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="SM120 required"
)
@pytest.mark.parametrize("state", ["saved_product", "gate_up_bf16", "gate_up_mxfp8"])
def test_panel_backward_fullgraph(state):
    from rtx._moe_reference import operational_reference
    from tests.test_moe_compiler_execution import _check, _example, _public, _result

    shape = (1024, 512, 8, 512, 4, 128)
    initial = replace(DEFAULT_MOE_CONFIG, training_state=state, save_expert_output=True)
    config = replace(next(panel_candidates(shape, initial)), backward_panels=(128, 4))
    fn = _public(config)
    compiled = torch.compile(fn, fullgraph=True, dynamic=False)
    for seed in (183, 344):
        args, dy = _example((1024, 512, 8, 4, 128), seed=seed)
        ref = operational_reference(*args, dy, gate_up_state=config.gate_up_state)
        _check(_result(fn, args, dy), ref)
        _check(_result(compiled, args, dy), ref)
