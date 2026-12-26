"""Final E128 forward-only MXFP8 intervention."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HOME SM120")
def test_mixed_forward_and_saved_nv_adjoint(monkeypatch):
    from benchmarks import situ_rotary_panels as rotary
    from benchmarks import train_situ_neighbors as control
    from benchmarks.situ_last_forward import (
        DirectPair,
        LastO,
        LastQKV,
        direct,
        fp8,
        mx_linear,
    )
    from rtx.models.decoder import RotaryEmbedding

    control.settings()
    a = control.configuration("muon", control.study.load(control.REFERENCE))
    torch.manual_seed(419)

    def sample(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    x = sample(32768, 768)
    w = sample(2304, 768)
    n = sample(2, 64)
    c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
    plan = (tuple(a.rotary_panels["mx"]), *a.tuning["qkvnv"][1:], a.qk_tiles)
    y = LastQKV.apply(x, w, n, c, s, plan)
    g = [torch.randn_like(t) for t in y]
    before = torch.cuda.get_rng_state()
    grads = torch.autograd.grad(y, (x, w, n), g)
    after = torch.cuda.get_rng_state()
    assert not torch.equal(before, after)

    # Supply the same MXFP8 forward tensors to the unmodified NVFP4 adjoint.
    def use_mx(x, w, n, c, s, rows, tile, order):
        return rotary.mx_stream(x, w, n, c, s, rows, tile)

    monkeypatch.setattr(rotary, "panels", use_mx)
    torch.cuda.set_rng_state(before)
    ref = DirectPair.apply(x, w, n, c, s, plan)
    target = torch.autograd.grad(ref, (x, w, n), g)
    assert torch.equal(torch.cuda.get_rng_state(), after)
    assert all(
        torch.equal(i, j) and torch.isfinite(i).all()
        for i, j in zip((*y, *grads), (*ref, *target), strict=True)
    )
    o = sample(768, 768)
    cfg, _ = mx_linear(a.tuning["outmx"], 32768, 768, 768)
    key = fp8._intern_prequant_config(cfg)
    args = a.tuning["outnv"]
    y = LastO.apply(x, o, False, key, *args[1:])
    with torch.no_grad():
        expected = fp8.mxfp8_linear(x, o, autotune=False, dynamic_config=cfg)
    assert torch.equal(y, expected)
    g = torch.randn_like(y)
    before = torch.cuda.get_rng_state()
    grads = torch.autograd.grad(y, (x, o), g)
    after = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(before)
    nv = direct._Direct.apply(x, o, False, *args)
    assert not torch.equal(y, nv)
    target = torch.autograd.grad(nv, (x, o), g)
    assert torch.equal(torch.cuda.get_rng_state(), after) and not torch.equal(
        before, after
    )
    assert all(
        torch.equal(i, j) and torch.isfinite(i).all()
        for i, j in zip(grads, target, strict=True)
    )
