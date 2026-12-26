"""Check the logical matrices and optimizer boundaries in the MoE pilot."""

import pytest
import torch
from torch import nn

from benchmarks.eden_sparse import expert_step
from benchmarks.train_eden_projection import HiddenMuon


@pytest.mark.parametrize("gate_up", [True, False])
def test_expert_step_matches_separate_muon(gate_up):
    gen = torch.Generator().manual_seed(71)
    shape = (3, 16, 32) if gate_up else (3, 32, 8)
    w = torch.randn(shape, generator=gen) * 0.02
    buf = torch.zeros_like(w)
    view = (-1, 8, 32) if gate_up else shape
    params = [nn.Parameter(x.clone()) for x in w.view(view)]
    opt = torch.optim.Muon(
        params,
        lr=0.0003,
        weight_decay=0.1,
        adjust_lr_fn="match_rms_adamw",
        nesterov=True,
        ns_steps=5,
    )
    for _ in range(3):
        w.grad = torch.randn(shape, generator=gen)
        w.grad.view(view)[0].zero_()
        w.grad.view(view)[1].mul_(100.0)
        for p, g in zip(params, w.grad.view(view), strict=True):
            p.grad = g.clone()
        opt.step()
        expert_step(w, buf, gate_up)
        torch.testing.assert_close(
            w.view(view), torch.stack(params), rtol=0.0, atol=1.0e-7
        )
        torch.testing.assert_close(
            buf.view(view),
            torch.stack([opt.state[p]["momentum_buffer"] for p in params]),
        )


def test_sparse_ownership():
    model = nn.Module()
    model.layers = nn.Module()
    mlp = model.layers.mlp = nn.Module()
    mlp.gate_up = nn.Parameter(torch.empty(3, 16, 32))
    mlp.down = nn.Parameter(torch.empty(3, 32, 8))
    mlp.shared_gate_up = nn.Parameter(torch.empty(64, 32))
    mlp.shared_down = nn.Parameter(torch.empty(32, 32))
    mlp.router = nn.Linear(32, 32)
    model.head = nn.Linear(32, 12)
    trainer = HiddenMuon(model, list(model.parameters()))
    assert [(id(w), gu) for w, _, gu in trainer.banks] == [
        (id(mlp.gate_up), True),
        (id(mlp.down), False),
    ]
    assert [len(parts) for _, parts in trainer.slices] == [2, 1]
    assert {id(p) for p in trainer.adam.param_groups[0]["params"]} == {
        id(p) for module in (mlp.router, model.head) for p in module.parameters()
    }


def test_prepare_after_factory_eviction():
    from rtx.kernels.situ_eden import prepare
    from rtx.kernels.situ_square_weights import ReusePack

    op = prepare("linear_native_row", rotation_size=16)
    nested = ReusePack(op, prepare("dx"))
    compiled = {op: 1, nested: 2}
    for width in range(1, 33):
        prepare("dx", static_width=128 * width)
    new = prepare("linear_native_row", rotation_size=16)
    assert new is not op
    assert compiled[new] == 1
    assert compiled[ReusePack(new, prepare("dx"))] == 2


def test_prepare_distinct_specializations():
    from rtx.kernels.situ_eden import Prepare

    options = [
        {"mode": "dx_observe"},
        {"mode": "dx_row"},
        {"rows": 128, "groups": 16},
        {"rows": 128, "groups": 32},
        {"rows": 256, "groups": 16},
        {"cols": 64},
        {"aligned": False},
        {"vpl": 8},
        {"pack_scales": True},
        {"segment": 128},
        {"panel": 128},
        {"reverse": True},
        {"rotation_size": 16},
        {"static_width": 768},
    ]
    ops = [Prepare(**({"mode": "dx"} | kwargs)) for kwargs in options]
    assert len({Prepare("dx"), *ops}) == len(options) + 1


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_compiled_plan_survives_eviction():
    from rtx.experimental_situ_eden import _prepare
    from rtx.kernels.mxfp8_saved import _compile
    from rtx.kernels.situ_eden import prepare

    x = torch.randn(256, 768, dtype=torch.bfloat16, device="cuda")
    signs = torch.rand(128, device="cuda")
    ref = _prepare(x, [signs], "dx", rotation_size=16)
    before = _compile.cache_info()
    for width in range(1, 33):
        prepare("dx", static_width=128 * width)
    actual = _prepare(x, [signs], "dx", rotation_size=16)
    after = _compile.cache_info()
    assert after.hits == before.hits + 1 and after.misses == before.misses
    for a, b in zip(actual, ref, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
