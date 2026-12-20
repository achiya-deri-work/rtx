"""RMSNorm bounds, optimizer-maintained NVFP4 factors and graph replay."""

import math

import pytest
import torch
from torch import nn

from benchmarks.sparse_outer import factors, prepare_evaluation
from rtx.fp4 import _outer_tensor_scale


def test_bound_and_weight_rounding():
    gamma = torch.ones(4, 768)
    gamma[:, 0] = torch.tensor([1.0, -3.5, 10.0, 0.0])
    peaks = torch.tensor(
        [[0, 0], [0, 0.25], [0.1, 0.328125], [0.5, 2]], dtype=torch.bfloat16
    )
    scales, maxima = factors(gamma, peaks, peaks.flip(0))
    assert scales[0, 0].item() == 1 / 32
    assert (scales[:, 0] * 2688 >= gamma.abs().amax(1) * math.sqrt(768)).all()
    assert (scales * 2688 >= maxima).all()
    expected = torch.cat([_outer_tensor_scale(t, "power2") for t in peaks])
    assert torch.equal(expected, scales[:, 1])
    assert torch.equal(expected.flip(0), scales[:, 2])


def small(device):
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Module() for _ in range(2)])
    for b in model.blocks:
        b.mid = nn.RMSNorm(768)
        b.gu = nn.Parameter(torch.zeros(128, 768, dtype=torch.bfloat16))
        b.down = nn.Parameter(torch.ones(768, 128, dtype=torch.bfloat16))
        b.precision = "nvfp4"
    return model.to(device)


def test_rebuild_from_weights_and_sticky_error():
    model = small("cpu")
    keys = list(model.state_dict())
    state = prepare_evaluation(model)
    assert list(model.state_dict()) == keys
    assert state.scales[1, 1].item() == 1
    state.peaks["gu"][1, 0] = torch.inf
    state.refresh()
    state.peaks["gu"].zero_()
    state.refresh()
    with pytest.raises(FloatingPointError, match="Invalid NVFP4"):
        state.check()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")
@pytest.mark.parametrize("arm", ["compact", "wide"])
def test_hybrid_captured_optimizer_and_reload(arm):
    from benchmarks.sparse_update import CompactTrainer, FusedTrainer

    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        model = small("cuda")
        model.hybrid_outer = True
        cls = CompactTrainer if arm == "compact" else FusedTrainer
        trainer = cls(model)
        for p in trainer.params:
            p.grad = torch.full_like(p, 0.001)
        trainer.publish_gradients()
        trainer.prepare_update()
        trainer.reset_optimizer()
        trainer.lr.fill_(0.00035)
        first = trainer.outer.scales.clone()
        # Cross both the normal input bound and a weight exponent boundary.
        for p, m in zip(trainer.params, trainer.master, strict=True):
            if p is model.blocks[1].mid.weight:
                m.fill_(-8)
            if p is model.blocks[1].down:
                m.fill_(4)
        trainer.update_graph.replay()
        trainer.outer.check()
        trainer.check_peaks()
        assert (model.blocks[1].nvfp4_outer > first[1]).tolist() == [True, False, True]
        restored = small("cuda")
        restored.load_state_dict(model.state_dict(), strict=True)
        reload_state = prepare_evaluation(restored)
        assert torch.equal(trainer.outer.scales, reload_state.scales)
        assert all(
            torch.equal(b.nvfp4_outer, row)
            for b, row in zip(model.blocks, reload_state.scales, strict=True)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_outer_matches_current_outputs_and_gradients(activation):
    from rtx._nvfp4_moe import prepared
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(731)
    route = make_route(257, 8, 3, "cuda")
    route.route_weights.requires_grad_()
    x, gu, down = [
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
        for shape in ((257, 128), (8, 256, 128), (8, 128, 128))
    ]
    leaves = x, gu, down, route.route_weights
    dy = torch.randn_like(x, dtype=torch.float32)
    outer = torch.cat([_outer_tensor_scale(t, "power2") for t in (x, gu, down)])
    outer[0] = 1 / 32
    a = prepared(x, gu, down, route, activation=activation)
    b = prepared(x, gu, down, route, outer=outer, activation=activation)
    assert torch.equal(a, b)
    torch.testing.assert_close(
        torch.autograd.grad(a, leaves, dy),
        torch.autograd.grad(b, leaves, dy),
        atol=0,
        rtol=0,
    )
    with pytest.raises(ValueError, match="three contiguous"):
        prepared(x, gu, down, route, outer=outer[:2])


@pytest.mark.parametrize(
    "arm, precision", [("reference", "nvfp4"), ("compact", "mxfp8"), ("wide", "bf16")]
)
def test_invalid_hybrid_recipe(arm, precision):
    from benchmarks.sparse_update import configure_study

    model = small("cpu")
    for block in model.blocks:
        block.precision = precision
    with pytest.raises(ValueError, match="Hybrid scales require"):
        configure_study(model, arm, outer_scales="hybrid")
