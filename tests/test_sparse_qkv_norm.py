"""Aligned MXFP8 QKV preparation and the D768 sparse norm adjoint."""

from dataclasses import replace

import pytest
import torch

from rtx.fp8_bwd import DEFAULT_MXFP8_BWD_CONFIG
from rtx.kernels.mxfp8 import MXFP8Problem

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")


def test_vector_proposal_and_guards():
    from rtx.autotune.adapters import make_mxfp8_bwd_adapter
    from rtx.autotune.effort import AutotunePolicy, make_effort_autotuner
    from rtx.autotune.store import InMemoryTuningStore
    from tests.test_pingpong import DEVICE

    p = MXFP8Problem(7680, 2304, 768)
    adapter = make_mxfp8_bwd_adapter(p, None, device=DEVICE)
    tuner = make_effort_autotuner(
        adapter, InMemoryTuningStore(), AutotunePolicy.preset("quick")
    )
    vector = [
        p.config
        for p in tuner.coverage_proposals
        if p.config.quant_schedule == "vector_quad"
    ]
    assert vector
    for config in vector:
        assert adapter.rejection(config) is None
        assert adapter.deserialize_fn(adapter.serialize_fn(config)) == config
        assert adapter.extra_features_fn(config)["backward_shared_g_quant"] == 1.0
        for key in ("k", "m", "n"):
            assert config.implementation_rejection(replace(p, **{key: 96}))
    assert DEFAULT_MXFP8_BWD_CONFIG.quant_schedule == "quad"


@gpu
@pytest.mark.parametrize("m,n,k", [(128, 128, 128), (256, 512, 768), (7680, 2304, 768)])
def test_both_dy_orientations_and_weight_input_bytes(m, n, k):
    from rtx.kernels.mxfp8_quant import compile_mxfp8_backward_quad_quant
    from rtx.kernels.mxfp8_vector_quad import compile_vector_quad

    if m == 128:
        for dims in ((0, 128, 128), (128, 192, 128), (128, 128, 2**24)):
            with pytest.raises(ValueError):
                compile_vector_quad(*dims)
    torch.manual_seed(841)
    dy, w, x = [
        torch.randn(a * b + 1, device="cuda", dtype=torch.bfloat16)
        for a, b in [(m, n), (n, k), (m, k)]
    ]
    for t in (dy, w, x):
        t[:128].zero_()
        t[128:192] = 448.0
    b = DEFAULT_MXFP8_BWD_CONFIG
    control = compile_mxfp8_backward_quad_quant(
        m, k, n, n, k, m, b.dx.quant_a, b.dx.resolved_quant_b()
    )
    candidate = compile_vector_quad(m, n, k)
    shapes = [(m, n), (k, n), (n, m), (k, m)]
    ref = [torch.empty(s, device="cuda", dtype=torch.float8_e4m3fn) for s in shapes]
    ref += [
        torch.empty(
            (i // 128, j // 128, 512), device="cuda", dtype=torch.float8_e8m0fnu
        )
        for i, j in shapes
    ]
    dst = [torch.empty_like(t) for t in ref]
    for offset in (0, 1):
        a, b, d = (
            t[offset : offset + i * j].view(i, j)
            for t, (i, j) in zip((dy, w, x), ((m, n), (n, k), (m, k)), strict=True)
        )
        control(a.contiguous().clone(), b.clone(), a.clone(), d.clone(), *ref)
        candidate(a, b, torch.zeros_like(a), d, *dst)
        for u, v in zip(ref, dst, strict=True):
            assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))


@gpu
@pytest.mark.parametrize("with_branch", [False, True])
def test_warp_norm_gradient_and_skip(with_branch):
    from rtx._rms_residual import residual_norm

    torch.manual_seed(842)
    norm = torch.nn.RMSNorm(768, eps=1e-5, device="cuda")
    x = torch.randn(512, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    branch = (
        torch.randn_like(x, dtype=torch.float32, requires_grad=True)
        if with_branch
        else None
    )
    dy = torch.randn_like(x)
    bypass = torch.randn_like(x)
    y, z = residual_norm(x, branch, norm)
    assert torch.equal(z, x + branch.bfloat16() if with_branch else x)
    ref, inv = torch.ops.aten._fused_rms_norm(z.float(), [768], norm.weight, 1e-5)
    torch.testing.assert_close(y, ref.bfloat16(), rtol=0, atol=0)
    u = z.float() * inv
    g = dy.float() * norm.weight
    expect = bypass.float() + (g - u * (u * g).mean(1, keepdim=True)) * inv
    inputs = (x, norm.weight, branch) if with_branch else (x, norm.weight)
    dx, dw, *rest = torch.autograd.grad((y, z), inputs, (dy, bypass))
    torch.testing.assert_close(dw, (dy.float() * u).sum(0), atol=5e-5, rtol=1e-5)
    assert (dx != expect.bfloat16()).float().mean() < 0.0002
    if with_branch:
        assert rest[0].dtype == torch.float32
        torch.testing.assert_close(rest[0], expect, atol=2e-6, rtol=2e-6)
        assert torch.equal(dx, rest[0].bfloat16())


def test_saved_shared_candidate_is_opt_in(monkeypatch):
    from rtx.autotune import mlp
    from tests.test_pingpong import DEVICE

    monkeypatch.setattr(mlp, "_validate", lambda *a: None)
    monkeypatch.setattr(mlp, "_mlp_hardware", lambda _: DEVICE)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    x, gu, down = [
        torch.empty(*shape, dtype=torch.bfloat16, device="meta")
        for shape in ((7680, 768), (512, 768), (768, 256))
    ]
    for state in ("bf16", "mxfp8"):
        adapter = mlp.make_mlp_adapter(
            x, gu, down, backward_state=state, _reference_cache={"values": (x, None)}
        )
        seeds = mlp.mlp_structural_seeds(adapter, "mxfp8", "train")
        vector = [
            c for c in seeds[:5] if c.gate_backward.quant_schedule == "vector_quad"
        ]
        if state == "bf16":
            assert not vector
            continue
        assert len(vector) == 1
        c = vector[0]
        assert adapter.rejection(c) is None
        assert c.saved_reblock and c.gate_backward.dw.split_reduction == 4
        assert c.down_backward.dw.split_reduction == 8
        assert adapter.deserialize(adapter.serialize(c)) == c
