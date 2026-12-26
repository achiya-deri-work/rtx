"""Check logical vocabulary alignment, RMSNorm and interleaved QKV gradients."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import d512_rotary as rot
from benchmarks import situ_h128_front as front
from benchmarks.situ_h128_rotary import DirectPair
from rtx.models.decoder import RotaryEmbedding


def test_head():
    head = torch.nn.Linear(64, 257, bias=False, dtype=torch.bfloat16)
    model = SimpleNamespace(
        lm_head=head, embed_tokens=SimpleNamespace(weight=head.weight)
    )
    source = head.weight
    x = torch.randn(4, 16, 64, dtype=head.weight.dtype, requires_grad=True)
    expected = head(x)
    dy = torch.randn_like(expected)
    front.align_head(model)
    actual = head(x)
    assert source is head.weight and actual.shape == (4, 16, 257)
    for a, b in zip(
        (actual, *torch.autograd.grad(actual, (x, source), dy)),
        (expected, *torch.autograd.grad(expected, (x, source), dy)),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=0.01, rtol=0.01)
    model.embed_tokens.weight = source.clone()
    with pytest.raises(ValueError, match="tied"):
        front.align_head(model)


@pytest.mark.parametrize("width", [768, 1024])
@pytest.mark.parametrize("batch", [4, 64])
def test_packed_prenorm(width, batch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120")
    torch.manual_seed(745)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
    x = rand(batch * 512, width)
    x[::7] = 0
    x[::13] *= 1e-6
    g = rand(width)
    g[::5] = 0
    w = rand(3 * width, width) * 0.02
    qk = rand(2, 64)
    leaves = tuple(t.requires_grad_() for t in (x, g, w, qk))
    grads = [rand(batch, 512, width // 64, 64) * 0.02 for _ in range(3)]
    plan = ("plain", "k256", "plain", "dw_first")

    def run(mode):
        torch.cuda.manual_seed(913)
        if mode == "ref":
            z, *_ = rot.dw.pre._Norm.apply(x, g, w, "base")
            result = DirectPair.apply(z, w, qk, c, s, plan)
        else:
            result = rot.QKV.apply(x, g, w, qk, c, s, (*plan, mode == "early"))
        return (
            *result,
            *torch.autograd.grad(result, leaves, grads),
            torch.cuda.get_rng_state(),
        )

    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        expected = run("ref")
        for mode in ("regen", "early"):
            for i, (a, b) in enumerate(zip(run(mode), expected, strict=True)):
                assert torch.equal(a, b), i


@pytest.mark.parametrize("width", [768, 1024])
@pytest.mark.parametrize("rows", [4, 8, 16])
def test_residual(width, rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120")
    from benchmarks.situ_h128_residual import Residual

    torch.manual_seed(713)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    x = rand(4, 512, width)
    y = rand(*x.shape)
    y[:, ::3] = -x[:, ::3]
    g = rand(width)
    g[::5] = 0
    leaves = [a.requires_grad_() for a in (x, y, g)]
    z = x + y
    v = z.float()
    t = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6) * g.float()
    out = Residual.apply(x, y, g, rows)
    assert torch.equal(z, out[0]) and torch.equal(t.bfloat16(), out[1])
    grads = (rand(*x.shape), rand(*x.shape))
    truth = torch.autograd.grad((z, t.bfloat16()), leaves, grads)
    actual = torch.autograd.grad(out, leaves, grads)
    for a, b in zip(actual, truth, strict=True):
        for j in (0, 1):
            u = a[:, j::3] if a.ndim == 3 else a
            r = b[:, j::3] if b.ndim == 3 else b
            assert (u.float() - r.float()).norm() < 0.005 * r.float().norm()
