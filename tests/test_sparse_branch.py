"""Residual damping and QKV packing checks for the sparse training study."""

import pytest
import torch

from benchmarks.train_sparse_mlm import damp_residual


@pytest.mark.parametrize("k", [0.5, 1.0, 2.0])
def test_damping_is_token_local_and_differentiable(k):
    branch = torch.tensor([[0.0, 0.0], [3.0, -4.0], [-0.2, 0.5]], requires_grad=True)
    grad = torch.tensor([[1.0, -1.0], [0.0, 1.0], [0.5, -1.0]])
    assert damp_residual(branch, None) is branch
    assert damp_residual(branch, 0.0) is branch
    result = damp_residual(branch, k)
    inv = (1 + (k * branch).square().mean(-1, keepdim=True)).rsqrt()
    torch.testing.assert_close(result, branch * inv)
    result.backward(grad)
    correction = branch * (branch * grad).mean(-1, keepdim=True)
    torch.testing.assert_close(branch.grad, grad * inv - k**2 * inv**3 * correction)
    bf = branch.detach().bfloat16()
    assert torch.equal(damp_residual(bf, k), damp_residual(bf.float(), k).bfloat16())


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("batch", [30, 60])
def test_inverse_pack_matches_separate_operands(batch):
    from rtx import _mxfp8_cute as mx
    from rtx.kernels.mx_attention_cute import launch
    from rtx.kernels.mxfp8_inverse_pack import InverseQKVPack
    from rtx.kernels.mxfp8_saved import launch as run
    from rtx.kernels.mxfp8_vector_quad import GateTransposes, VectorQuad

    torch.manual_seed(842)
    n = batch * 512

    def bf(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = bf(n, 36, 64).chunk(3, 1)
    cu = torch.arange(0, n + 1, 512, dtype=torch.int32, device="cuda")
    plan = mx.native_plan(64, hq=12, hk=12, bound=512, batch=batch)
    ang = torch.randn(n, 32, device="cuda")
    tables = [
        torch.ones(2, 1, 64, device="cuda"),
        torch.zeros(12, 1, 1, device="cuda"),
        ang.sin(),
        ang.cos(),
    ]
    state = mx._forward(
        q, k, v, cu, 512, 0, False, tables, 1e-5, list(plan), None, 0, True
    )
    pack = state[4:]
    dq = torch.randn(n, 12, 64, device="cuda")
    dkv = bf(n, 36, 64)
    joint = dkv.clone()
    x, wt = bf(n, 768), bf(2304, 768)
    sizes = [n * 2304, 2304 * 768, 2304 * n, 768 * n]
    outs = [
        torch.empty(i // d, dtype=torch.uint8, device="cuda")
        for d in (1, 32)
        for i in sizes
    ]
    partial = torch.empty(n // 16, 24, 64, device="cuda")
    args = (dq, dkv, *tables, *pack[:2], pack[-2], *pack[2:4], pack[-1])
    launch(
        mx.Inverse(12, 64, 16, hq=12, unroll=2, combined=True),
        n,
        1,
        1,
        *args,
        joint,
        joint,
        partial,
    )
    run(VectorQuad(n, 2304, 768), n, 2304, joint, wt, x, *outs)
    actual = [torch.full_like(a, 255) for a in outs]
    y, w, yt, xt, sy, sw, syt, sxt = actual
    run(InverseQKVPack(sequence_panel=True), n, 64, *args, y, sy, yt, syt)
    run(GateTransposes(n, 2304, 768), n, 2304, x, wt, xt, w, sxt, sw)
    for expected, got in zip(outs, actual, strict=True):
        assert torch.equal(expected, got)


@pytest.mark.parametrize("k", [0.5, 1.0, 2.0])
def test_moe_group64_locality_and_gradient(k):
    torch.manual_seed(843)
    branch = torch.randn(3, 768, requires_grad=True)
    grad = torch.randn_like(branch)
    out = damp_residual(branch, k, group_size=64)
    reference = torch.cat(
        [damp_residual(chunk, k) for chunk in branch.split(64, dim=-1)], -1
    )
    torch.testing.assert_close(out, reference)
    torch.testing.assert_close(
        torch.autograd.grad(out, branch, grad)[0],
        torch.autograd.grad(reference, branch, grad)[0],
    )
    changed = branch.detach().clone()
    changed[1, 64:128] *= 1000
    changed.requires_grad_()
    y = damp_residual(changed, k, group_size=64)
    assert torch.equal(y[0], out[0])
    assert torch.equal(y[1, 128:], out[1, 128:])
    assert (
        torch.count_nonzero(torch.autograd.grad(y[1, :64].sum(), changed)[0][:, 64:])
        == 0
    )
    assert damp_residual(branch, 0, group_size=64) is branch


def test_grouped_moe_keeps_attention_residual(monkeypatch):
    from benchmarks import train_sparse_mlm as study
    from rtx import _mxfp8_cute_projected as proj
    from rtx import _rms_residual as norm

    with torch.device("meta"):
        block = study.Block("silu", "bf16", attention="mxfp8", moe_group64_k=2.0)
    block.qkv_mode = "vector"
    block.mid = torch.nn.Identity()
    block.pre = torch.nn.Identity()
    skip = torch.ones(2, 768, dtype=torch.bfloat16)
    combined = torch.arange(1536, dtype=torch.float32).view(2, -1) / 1000
    expected = torch.cat([damp_residual(c, 2.0) for c in combined.split(64, -1)], -1)

    def attention(*args):
        assert args[12] is skip
        return skip * 3

    monkeypatch.setattr(proj, "projected_cute", attention)
    monkeypatch.setattr(study.rtx, "mxfp8_linear", lambda x, *a, **kw: x.repeat(1, 3))
    monkeypatch.setattr(block, "route", lambda z: None)
    monkeypatch.setattr(study.rtx, "bf16_routed_experts", lambda *args: combined)
    monkeypatch.setattr(norm, "residual_norm", lambda x, *args: (x, x))
    result = block(skip, None, None)
    assert torch.equal(result, skip * 3 + expected.bfloat16())
    stream, branch = block(skip, None, None, defer=True)
    assert torch.equal(stream, skip * 3)
    torch.testing.assert_close(branch, expected)
