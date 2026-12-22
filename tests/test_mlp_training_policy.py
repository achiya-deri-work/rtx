"""Public schedule inspection and the no-search training path."""
from dataclasses import replace

import pytest
import torch

import rtx


@pytest.mark.parametrize("state", ["recompute", "mxfp8", "bf16"])
def test_live_policy_is_phase_and_execution_specific(monkeypatch, state):
    from rtx import _mlp_autotune as runtime
    from rtx.runtime import BoundedCache

    selections = BoundedCache(4)
    monkeypatch.setattr(runtime, "SELECTIONS", selections)
    layer = rtx.MXFP8MLP(512, 1024, device="meta", autotune="cache", backward_state=state)
    x = torch.empty(4, 4096, 512, dtype=torch.bfloat16, device="meta")
    initial = layer.config
    direct = replace(initial, gate_backend="prequant")
    replay = replace(initial, down_backend="prequant")
    inference = replace(initial, backward_overlap=True)
    def seed(training, private, backward, plan):
        key = runtime._selection_key(x, layer.gate_up_weight, layer.down_weight,
                                     "silu", layer._first_hit_spec, training, private, backward)
        selections[key] = runtime._Selection(plan.to_json(), "disk")
    assert layer.policy_for(x, with_source=True) == (initial, "mxfp8", "initial")
    seed(True, False, state, direct)
    seed(True, True, "recompute", replay)
    seed(False, False, "recompute", inference)
    assert layer.policy_for(x, with_source=True) == (direct, "mxfp8", "disk")
    assert layer.policy_for(x, replay=True)[0] == (replay if state == "recompute" else direct)
    with torch.no_grad():
        assert layer.policy_for(x)[0] == inference
    layer.down_weight.requires_grad_(False)
    assert layer.policy_for(x)[0] == (direct if state == "recompute" else initial)
    assert selections.hits == selections.misses == 0
    layer.configure_shape_(x, config=replay)
    assert layer.policy_for(x)[0] == replay


@pytest.mark.parametrize("m,k,h,o", [(2048,256,512,384), (4096,512,1024,512),
                                    (16384,512,256,512), (8192,1024,2048,1024)])
@pytest.mark.parametrize("state", ["recompute", "mxfp8"])
def test_untuned_training_schedule_and_explicit_overrides(m,k,h,o,state):
    from rtx.kernels.mxfp8 import MXFP8Problem

    layer = rtx.MXFP8MLP(k, h, o, device="meta", backward_state=state)
    x = torch.empty(2, m//2, k, dtype=torch.bfloat16, device="meta")
    config, precision, source = layer.policy_for(x, with_source=True)
    assert (precision, source, layer.backward_state) == ("mxfp8", "default", state)
    assert config.saved_reblock == (state == "mxfp8")
    assert config.gate_backend == config.down_backend == config.recompute_backend == "prequant"
    assert config == rtx.MXFP8MLPConfig.from_json(config.to_json())
    for plan, n, width in ((config.gate_backward, 2*h, k), (config.down_backward, o, h)):
        assert plan.implementation_rejection(MXFP8Problem(m, n, width)) is None
        assert plan.dw.backend == "decomposed"
        if plan.dw.split_reduction > 1:
            assert plan.dw.reduction == "split_fp32_workspace"
            assert plan.dw.split_reduction * n * width * 4 <= 16 * 1024**2
    with torch.inference_mode():
        assert layer.policy_for(x)[0] == rtx.MXFP8MLPConfig()
    layer.config = rtx.MXFP8MLPConfig()
    assert layer.policy_for(x, with_source=True) == (layer.config, "mxfp8", "explicit")
    layer.configure_shape_(x, config=config)
    assert layer.policy_for(x, with_source=True) == (config, "mxfp8", "shape")


@pytest.mark.parametrize("m,options", [(128,{}),(4097,{}),(4096,dict(activation="gelu")),
                                      (4096,dict(backward_state="bf16")),
                                      (4097,{"backward_state": "mxfp8"}),
                                      (4096,dict(precision="bf16_gate")),
                                      (4096,dict(config=rtx.MXFP8MLPConfig()))])
def test_preserve_existing_paths(m, options):
    layer = rtx.MXFP8MLP(512,1024,device="meta", **options)
    x = torch.empty(m,512,device="meta",dtype=torch.bfloat16)
    assert layer.policy_for(x)[0] == rtx.MXFP8MLPConfig()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM12x")
@pytest.mark.parametrize("state", ["recompute", "mxfp8"])
def test_training_default_fullgraph_gradients_and_pinned_replay(state):
    from tests.test_mxfp8_mlp import reference

    torch.manual_seed(1731)
    layer = rtx.MXFP8MLP(256,512,384,device="cuda",backward_state=state)
    x = torch.randn(2,1024,256,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    dy = torch.randn(2,1024,384,device="cuda",dtype=torch.bfloat16)
    leaves = (x, *layer.parameters())
    config = rtx.MXFP8MLPConfig.from_json(layer.policy_for(x)[0].to_json())
    with torch.no_grad():
        y_ref, grads = reference(*leaves,dy,"silu")
    compiled = torch.compile(layer, fullgraph=True, dynamic=False)
    first, second = compiled(x), compiled(x)
    for y in (second, first, rtx.mxfp8_mlp(*leaves,config=config,backward_state=state)):
        for actual, expected in zip((y,*torch.autograd.grad(y,leaves,dy)),(y_ref,*grads),strict=True):
            error = (actual.float()-expected.float()).norm()/expected.float().norm()
            assert error < .025
    layer.down_weight.requires_grad_(False)
    y = rtx.mxfp8_mlp(*leaves,backward_state=state)
    torch.testing.assert_close(torch.autograd.grad(y, x, dy)[0], grads[0], atol=.01, rtol=.025)


@pytest.mark.parametrize("state", ["mxfp8", "recompute"])
def test_first_hit_shape_baseline_and_capture_mode(tmp_path, state):
    implicit = rtx.MXFP8MLP(512,1536,device="meta",autotune="balanced",
                            autotune_cache_dir=tmp_path,measurement_mode="outer_capture",
                            backward_state=state)
    explicit = rtx.MXFP8MLP(512,1536,device="meta",autotune="balanced",
                            autotune_cache_dir=tmp_path,config=rtx.MXFP8MLPConfig(),
                            backward_state=state)
    import json
    spec = json.loads(implicit._first_hit_spec)
    assert spec["shape_default"] and spec["measurement_mode"] == "outer_capture"
    assert "shape_default" not in json.loads(explicit._first_hit_spec)


@pytest.mark.parametrize("state", ["mxfp8", "recompute"])
def test_cache_miss_uses_actual_off_schedule(tmp_path, monkeypatch, state):
    from contextlib import nullcontext
    from rtx import _mlp_autotune as runtime
    from rtx.autotune import winners

    x = torch.empty(2048, 512, device="meta", dtype=torch.bfloat16)
    layer = rtx.MXFP8MLP(512, 1536, device="meta", backward_state=state, autotune="cache",
                         autotune_cache_dir=tmp_path, measurement_mode="outer_capture")
    off = rtx.MXFP8MLP(512, 1536, device="meta", backward_state=state)
    expected = off.policy_for(x)[0]
    assert layer.config != expected
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(winners, "load_runtime_winner", lambda *a, **kw: None)

    def key(problem, out_features, activation, training, initial, *args, **kwargs):
        assert initial == expected.to_dict()
        assert kwargs["measurement_mode"] == "outer_capture"
        return object()

    monkeypatch.setattr(runtime, "_mlp_runtime_winner_key", key)
    runtime._select(x, layer.gate_up_weight, layer.down_weight, "silu",
                    layer._first_hit_spec, True, backward_state=state)
    assert layer.policy_for(x, with_source=True) == (expected, "mxfp8", "cache_miss")
