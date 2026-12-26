"""Dense MXFP8 SwiGLU preactivation retention and the fused dual packing VJP."""

import pytest
import torch

from rtx.experimental_mxfp8_glu import (
    SavedSwiGLUSchedule,
    _adjoint,
    _forward,
    _key,
    saved_swiglu,
)

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def inputs():
    torch.manual_seed(713)

    def rand(m, k, s):
        return (torch.randn(m, k, device="cuda") * s).bfloat16().requires_grad_()

    m, k, h, o = 2048, 384, 640, 256
    return (rand(m, k, 1), rand(2 * h, k, 0.02), rand(o, h, 0.02)), rand(
        m, o, 0.01
    ).detach()


def test_schedule_rejection():
    with pytest.raises(ValueError, match="schedule"):
        SavedSwiGLUSchedule("128x64", "64x64")


@gpu
@pytest.mark.parametrize("state", ["bf16", "mxfp8"])
def test_dense_saved_oracle(state):
    from rtx._mlp_autotune import _independent_bwd_launch
    from rtx.mlp import _backward_keys, _dequant_op, mxfp8_mlp

    args, dy = inputs()
    x, gu, w = args
    m, k = x.shape
    o, h = w.shape
    with torch.no_grad():
        out, z, s, pre, codes = _forward(*args, state == "mxfp8")
        _, gk, dk = _backward_keys(_key(m, k, h, o), m, k, h, o)
        # Materialize the exact saved product and both BF16 gradient
        # planes, independently of the on-chip transpose and scaling.
        hidden = _dequant_op(z, s, h)
        dh, dd = _independent_bwd_launch(dy, hidden, w, dk)
        if codes.numel():
            pre = _dequant_op(pre, codes, h).view(m, 2 * h)
        g, u = pre.float().chunk(2, 1)
        sig = torch.sigmoid(g)
        dp = torch.cat(
            (dh.float() * u * sig * (1 + g * (1 - sig)), dh.float() * (g * sig)), 1
        ).bfloat16()
        dx, dg = _independent_bwd_launch(dp, x, gu, gk)
    baseline = mxfp8_mlp(*args)
    assert torch.equal(baseline, out)
    for gate in ("64x64", "128x64", "128x128", "base"):
        y = saved_swiglu(*args, state=state, schedule=SavedSwiGLUSchedule(gate))
        assert torch.equal(y, out)
        actual = torch.autograd.grad(y, args, dy)
        assert torch.equal(actual[-1], dd)
        for a, b in zip(actual, (dx, dg, dd), strict=True):
            assert float((a.float() - b.float()).norm() / b.float().norm()) < 0.002
        with torch.no_grad():
            same = _forward(*args, state == "mxfp8", gate)
            for a, b in zip(same, _forward(*args, state == "mxfp8"), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
@pytest.mark.parametrize("state", ["bf16", "mxfp8"])
def test_fused_and_compiled(state):
    args, dy = inputs()

    def fused(x, gu, w):
        return saved_swiglu(
            x, gu, w, state=state, schedule=SavedSwiGLUSchedule("128x64", "128x128")
        )

    compiled = torch.compile(
        fused, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for fn in (fused, compiled):
        y = fn(*args)
        other = (args[0].detach().mul(1.5).requires_grad_(), *args[1:])
        second = fn(*other)
        for tensors, out in [(other, second), (args, y)]:
            ref = saved_swiglu(*tensors, state=state)
            assert torch.equal(out, ref)
            got = torch.autograd.grad(out, tensors, dy)
            want = torch.autograd.grad(ref, tensors, dy)
            for a, b in zip(got, want, strict=True):
                assert torch.equal(a, b)


@gpu
def test_state_rejection_and_incomplete_gradients():
    args, dy = inputs()
    x, g, w = args
    with torch.no_grad():
        _, z, s, pre, c = _forward(*args, False)
        with pytest.raises(ValueError, match="aligned"):
            _adjoint(*args, dy, z, s, pre[:1], c, "separate")
        shifted = x.new_empty(x.numel() + 1)[1:].view_as(x)
        with pytest.raises(ValueError, match="aligned"):
            saved_swiglu(shifted, g, w)
        with pytest.raises(ValueError, match="2048"):
            saved_swiglu(x[:1024], g, w)
    only = saved_swiglu(x.view(4, 512, -1), g.detach(), w.detach())
    assert torch.isfinite(torch.autograd.grad(only, x, dy.view_as(only))[0]).all()


@gpu
@pytest.mark.parametrize("packed", [False, True])
def test_saved_operator_contracts(packed, monkeypatch):
    from rtx import _mlp_forward
    from rtx.experimental_mxfp8_glu import _policy, _save, _states

    # Torch 2.15's schema checker uses allclose on E4M3, which asks for
    # unsupported CUDA multiplication. Compare these buffers byte for byte.
    allclose = torch.allclose

    def check_buffers(lhs, rhs, *args, **kwargs):
        if lhs.dtype == rhs.dtype == torch.float8_e4m3fn:
            return torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))
        return allclose(lhs, rhs, *args, **kwargs)

    monkeypatch.setattr(torch, "allclose", check_buffers)
    args, dy = inputs()
    x, g, w = (t.detach() for t in args)
    m, k = x.shape
    o, h = w.shape
    z, s, a, b = _mlp_forward._allocate(x, g, w, _policy(m, k, h, o))
    pre, codes = _states(x, h, packed)
    buffers = [torch.empty_like(dy), z, s, *a, *b, pre, codes]
    # Private static-shape ops sit inside the explicit autograd.Function.
    checks = ("test_schema", "test_faketensor", "test_autograd_registration")
    operands = (x, g, w, buffers, packed, "base")
    _save(*operands)
    torch.library.opcheck(_save, operands, test_utils=checks)
    torch.library.opcheck(
        _adjoint, (x, g, w, dy, z, s, pre, codes, "128x128"), test_utils=checks
    )


@gpu
def test_tune_saved_state_scoping(tmp_path):
    from rtx.autotune.saved_swiglu import tune_saved_swiglu

    args, _ = inputs()
    rng = torch.cuda.get_rng_state()

    def tune(state):
        return tune_saved_swiglu(*args, state=state, output_dir=tmp_path, max_trials=2)

    a = tune("bf16")
    assert tune("bf16").config == a.config
    assert tune("mxfp8").context_id != a.context_id
    assert torch.equal(torch.cuda.get_rng_state(), rng)
