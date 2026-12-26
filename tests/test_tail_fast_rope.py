"""Check the decoder-specific rotary experiment against the original equation."""

import pytest
import torch

from benchmarks import tail_fast_rope as fast
from rtx.models.decoder import RotaryEmbedding, _apply_rope


def oracle(x, w, c, s):
    q, k, v = x.view(x.shape[0], x.shape[1], 3, -1, 64).unbind(2)

    def run(u, weight):
        z = u.float()
        t = (
            z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6) * weight.float()
        ).to(u.dtype)
        return _apply_rope(t.transpose(1, 2), c, s).transpose(1, 2)

    return run(q, w[0]), run(k, w[1]), v


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize(
    "compiled,rows,width",
    [(False, 4, 512), (True, 8, 512), (True, 8, 768), (True, 8, 1024)],
)
def test_interleaved(compiled, rows, width):
    torch.manual_seed(713)
    c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)

    def fn(x, w):
        return fast.Pair.apply(x, w, c, s, rows)

    if compiled:
        fn = torch.compile(
            fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
    pairs = []
    for i in range(2):
        x = torch.randn(4, 512, 3 * width, device="cuda").bfloat16()
        x[:, ::17] *= 1e-4
        x[:, ::31] = 0
        w = torch.randn(2, 64, device="cuda").bfloat16()
        w[:, ::5] = 0
        args = x.requires_grad_(), w.requires_grad_()
        pairs.append((args, fn(*args), oracle(*args, c, s)))
    for args, actual, expected in reversed(pairs):
        grad = tuple(torch.randn_like(y.contiguous()) for y in actual)
        for i, (a, b) in enumerate(
            zip(
                (*actual, *torch.autograd.grad(actual, args, grad)),
                (*expected, *torch.autograd.grad(expected, args, grad)),
                strict=True,
            )
        ):
            rel = ((a.float() - b.float()).norm() / b.float().norm()).item()
            assert rel < 0.006, (i, rel)
            if i == 2:
                assert torch.equal(a, b)


def test_view_geometry():
    x = torch.empty(1, 128, 1536, dtype=torch.bfloat16)
    w = torch.ones(2, 64, dtype=x.dtype)
    c = torch.zeros(128, 32)
    assert fast.check(x, w, c, c, 8) == (1, 128, 8)
    with pytest.raises(ValueError):
        fast.check(x, w, c.bfloat16(), c, 8)
