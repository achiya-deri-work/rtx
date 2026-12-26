"""Training and frozen layers must retain their exact NVFP4 forward recipe."""

import pytest
import torch
from torch import nn

import rtx
from rtx._frozen_eden import _fixed_operand, _plans
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU
from rtx.experimental_eden_projection import _pack_pair

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def matrix(n, k, device="cuda"):
    return nn.Parameter(torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.02)


def test_layout_and_policy():
    w = matrix(256, 128, "cpu")
    b = matrix(128, 128, "cpu")
    assert EdenProjection(w).weight is w
    assert EdenSiTU(w, b).down_weight is b
    with pytest.raises(TypeError, match="Parameter"):
        EdenProjection(w.detach())
    with pytest.raises(ValueError, match="BF16"):
        EdenProjection(nn.Parameter(w.t()))
    with pytest.raises(ValueError, match="gate_up"):
        EdenSiTU(b, w)
    with pytest.raises(ValueError, match="128"):
        EdenProjection(matrix(64, 128, "cpu"))
    with rtx.inference() as session, pytest.raises(ValueError, match="CUDA"):
        session.prepare(EdenProjection(w))
    for dense in (False, True):
        for k in (128, 256):
            plans = _plans(dense, k)
            assert len(set(plans)) == len(plans) == (3 + int(k == 256)) * (1 + dense)
            assert all(p.tile == "plain" or not p.k128 for p in plans)
            assert all(bool(p.gate) == dense for p in plans)


@gpu
@torch.inference_mode()
def test_one_operand_bytes():
    for offset in (0, 1):
        x = torch.randn(256 * 384 + 1, device="cuda", dtype=torch.bfloat16)[
            offset : offset + 256 * 384
        ].view(256, 384)
        w = matrix(512, 384).detach()
        x[0].zero_()
        x[1] *= 100
        a, b, c, d, f = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        for t, weight, q, s in ((x, False, a, b), (w, True, c, d)):
            u, v, g = _fixed_operand(t, weight)
            assert u.equal(q) and v.view(torch.uint8).equal(s.view(torch.uint8))
            assert g.equal(f)


@gpu
@pytest.mark.parametrize("dense", [False, True])
def test_eden_snapshot(dense, tmp_path):
    torch.manual_seed(456)
    src = (
        EdenSiTU(matrix(1024, 256), matrix(256, 512))
        if dense
        else EdenProjection(matrix(768, 256))
    )
    x = torch.randn(
        2, 128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    y = src(x)
    assert y.shape == (2, 128, 256 if dense else 768)
    y.backward(torch.randn_like(y))
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in (x, *src.parameters())
    )
    policy = rtx.AutotunePolicy.preset("quick", max_trials=3, max_seconds=30)
    with rtx.inference(
        nn.ModuleList([src, src]), cache_dir=tmp_path, policy=policy
    ) as parent:
        model = parent[0]
        assert model is parent[1] and not list(model.parameters()) and src.training
        ptrs = [p.data_ptr() for p in model.buffers()]
        assert model(x).equal(y)
        assert len(model._plans) == 1
        a = x.detach().flatten(0, 1)
        for sample in (a, -a * 2, torch.zeros_like(a)):
            ref = src(sample)
            for plan in _plans(dense, model.k):
                assert model._run(sample, plan).equal(ref), plan
        for k in (1, 129):
            padded = nn.functional.pad(a[:k], (0, 0, 0, (-k) % 128))
            assert model(a[:k]).equal(src(padded)[:k])
        opts = {
            "fullgraph": True,
            "dynamic": False,
            "options": {"triton.cudagraphs": False},
        }
        fn = torch.compile(model, **opts)
        ref = torch.compile(src, **opts)
        for sample in (a, -a * 2):
            assert fn(sample).equal(ref(sample))
        with rtx.inference(src, cache_dir=tmp_path, policy=policy) as another:
            assert another(x).equal(y)
        for p in src.parameters():
            p.zero_()
        assert model(x).equal(y)
        assert ptrs == [p.data_ptr() for p in model.buffers()]
        with pytest.raises(TypeError, match="dtype"):
            model.half()
        with pytest.raises(RuntimeError, match="inference"):
            model.train()
        with pytest.raises(ValueError, match="BF16"):
            model(a.float())
    with pytest.raises(RuntimeError, match="inference"):
        model(x)
