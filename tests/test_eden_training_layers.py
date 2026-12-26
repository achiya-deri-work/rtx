"""Per-shape module bindings for the experimental training recipes."""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

import rtx
from rtx.autotune.eden_projection import DirectSchedule, ProjectionSchedule
from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU
from rtx.experimental_eden_projection import eden_projection
from rtx.experimental_situ_eden import situ_eden


def matrix(n, d, device="cpu"):
    return nn.Parameter(torch.randn(n, d, device=device).mul_(0.02).bfloat16())


def test_policy_and_fallback():
    w = matrix(512, 256)
    x = torch.zeros(2, 128, 256, dtype=w.dtype)
    with pytest.raises(ValueError, match="gradient_policy"):
        EdenProjection(w, gradient_policy="auto")
    with pytest.raises(ValueError, match="compact_dw"):
        EdenProjection(w, gradient_policy="direct", compact_dw=True)
    mod = EdenProjection(w, compact_dw=True)
    assert mod.gradient_policy == "rht16"
    with pytest.raises(ValueError, match="CUDA"):
        mod.autotune_(x)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference"):
        mod.autotune_(x)
    with patch("rtx.experimental_eden_layers.eden_projection") as project:
        mod(x)
        assert project.call_args.kwargs["fused_peaks"]
        cfg = ProjectionSchedule(dw_tile="64x64")
        mod._training_plans[mod._key(x)] = SimpleNamespace(config=cfg)
        mod(x.flatten(0, 1))
        assert project.call_args.kwargs == {"packing": "fixed", **asdict(cfg)}
        mod(x[:1])
        assert project.call_args.kwargs["fused_peaks"]
        mod.to("cpu")
        assert mod.tuning_result(x) is None
    assert list(mod.state_dict()) == ["weight"]


def test_direct_binding():
    w = matrix(768, 256)
    layer = EdenProjection(w, gradient_policy="direct")
    x = torch.zeros(2, 128, 256, dtype=w.dtype)
    cfg = DirectSchedule(prepack=True, parallel="dw_first")
    layer._training_plans[layer._key(x)] = SimpleNamespace(config=cfg)
    with patch("rtx.experimental_eden_layers.direct_projection") as op:
        layer(x)
        assert op.call_args.kwargs == asdict(cfg)
        layer(x[:1])
        assert not op.call_args.kwargs


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("policy", ["direct", "rht16", "situ"])
def test_training_layer(policy, tmp_path):
    torch.manual_seed(481)
    if policy == "situ":
        layer = EdenSiTU(matrix(1024, 256, "cuda"), matrix(256, 512, "cuda"))
    else:
        layer = EdenProjection(matrix(768, 256, "cuda"), gradient_policy=policy)
    x = torch.randn(
        2, 128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    params = list(layer.parameters())
    for p in params:
        p.grad = torch.ones_like(p)
    old = [p.detach().clone() for p in params]
    keys = list(layer.state_dict())
    budget = rtx.AutotunePolicy.preset("quick", max_trials=2, max_seconds=60)
    state = torch.cuda.get_rng_state()
    with pytest.raises(ValueError, match="Choose"):
        layer.autotune_(x, effort="quick", tuning_policy=budget)
    for i in range(2):
        if i:
            budget = rtx.AutotunePolicy.preset("quick", max_trials=3, max_seconds=60)
        with torch.no_grad():
            assert (
                layer.autotune_(x, output_dir=tmp_path, tuning_policy=budget) is layer
            )
        result = layer.tuning_result(x.flatten(0, 1))
        assert result.evaluated_trials == (2 if i == 0 else 0)
        assert layer.tuning_result(x[:1]) is None
        assert layer.training and x.grad is None and x.requires_grad
        assert torch.equal(torch.cuda.get_rng_state(), state)
        assert list(layer.state_dict()) == keys
        for p, before in zip(params, old, strict=True):
            assert torch.equal(p, before) and (p.grad == 1).all()

    def run(fn):
        torch.cuda.set_rng_state(state)
        y = fn(x)
        return y, *torch.autograd.grad(y, (x, *params), torch.ones_like(y))

    def reference(value):
        if policy == "situ":
            return situ_eden(value, *params, schedule=result.config, rotation_size=16)
        kw = asdict(result.config)
        if policy == "direct":
            return direct_projection(value, *params, **kw)
        return eden_projection(value, *params, packing="fixed", **kw)

    torch.testing.assert_close(run(layer), run(reference), rtol=0, atol=0)
    opts = {
        "fullgraph": True,
        "dynamic": False,
        "options": {"triton.cudagraphs": False},
    }
    torch.testing.assert_close(
        run(torch.compile(layer, **opts)),
        run(torch.compile(reference, **opts)),
        rtol=0,
        atol=0,
    )
    with (
        torch.no_grad(),
        rtx.inference(layer, cache_dir=tmp_path, policy=budget) as packed,
    ):
        assert torch.equal(packed(x), layer(x))

    refine = rtx.AutotunePolicy.preset(
        "quick", max_trials=3, max_seconds=60, cache_behavior="refine"
    )
    layer.autotune_(x, output_dir=tmp_path, tuning_policy=refine)
    assert layer.tuning_result(x).evaluated_trials == 1


def test_direct_pipeline_options():
    w = matrix(512, 512)
    with pytest.raises(ValueError, match="direct"):
        EdenProjection(w, pipeline_search=True)
    with pytest.raises(ValueError, match="direct"):
        EdenProjection(w, prepack=False)
    with pytest.raises(ValueError, match="K512"):
        EdenProjection(matrix(512, 256), gradient_policy="direct", pipeline_search=True)
    with pytest.raises(ValueError, match="BF16"):
        EdenProjection(w, gradient_policy="direct", pipeline_search=True, prepack=True)
    for bad in ({"prepack": 1}, {"pipeline_search": 1}):
        with pytest.raises(TypeError):
            EdenProjection(w, gradient_policy="direct", **bad)
    x = torch.zeros(128, 512, dtype=w.dtype)
    layer = EdenProjection(
        w, gradient_policy="direct", pipeline_search=True, prepack=False
    )
    with patch("rtx.autotune.eden_projection.tune_direct_projection") as tune:
        layer._tune(x, rtx.AutotunePolicy.preset("quick"), {})
        assert tune.call_args.kwargs == {
            "pipeline_search": True,
            "prepack": False,
            "refine": False,
        }
    layer._training_plans[layer._key(x)] = SimpleNamespace(config=DirectSchedule())
    layer.prepack = None
    assert layer.tuning_result(x) is None
    assert list(layer.state_dict()) == ["weight"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_projection_pipeline_training_cache(tmp_path):
    torch.manual_seed(731)
    w = matrix(512, 512, "cuda")
    x = torch.randn(8, 512, 512, device="cuda", dtype=w.dtype, requires_grad=True)

    def layer():
        return EdenProjection(
            w, gradient_policy="direct", pipeline_search=True, prepack=False
        )

    # Both modules share the journal. Loading another parameter state must
    # work without serializing the compiled graph or the tuning result.
    first = layer()
    policy = rtx.AutotunePolicy.preset("quick", max_trials=8, max_seconds=90)
    state = torch.cuda.get_rng_state()
    first.autotune_(x, output_dir=tmp_path, tuning_policy=policy)
    plan = first.tuning_result(x).config
    assert not plan.prepack
    assert first.tuning_result(x).evaluated_trials == 8
    second = EdenProjection(
        nn.Parameter(torch.empty_like(w)),
        gradient_policy="direct",
        pipeline_search=True,
        prepack=False,
    )
    second.load_state_dict(first.state_dict())
    second.autotune_(x.flatten(0, 1), output_dir=tmp_path, tuning_policy=policy)
    assert second.tuning_result(x).evaluated_trials == 0
    assert second.tuning_result(x).config == plan and torch.equal(
        state, torch.cuda.get_rng_state()
    )
    assert second.tuning_result(x[:1]) is None

    def ref(x):
        return direct_projection(x, second.weight, **asdict(plan))

    def replay(fn):
        torch.cuda.set_rng_state(state)
        y = fn(x)
        grads = torch.autograd.grad(y, (x, second.weight), torch.ones_like(y))
        return y, *grads, torch.cuda.get_rng_state()

    opts = {
        "fullgraph": True,
        "dynamic": False,
        "options": {"triton.cudagraphs": False},
    }
    torch.testing.assert_close(replay(second), replay(ref), atol=0, rtol=0)
    torch.testing.assert_close(
        replay(torch.compile(second, **opts)),
        replay(torch.compile(ref, **opts)),
        atol=0,
        rtol=0,
    )
