"""Numerical contracts of the K-centering benchmark."""

import pytest
import torch

from benchmarks.study_bidi_center import Policy, center, means
from benchmarks.study_bidi_numerics import attention, quantize

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12, reason="requires RTX SM12x"
)


def test_mean_shift_leaves_probabilities_and_gradients_unchanged():
    rng = torch.Generator().manual_seed(142)
    q, k, v = [torch.randn(3, 13, 8, generator=rng, dtype=torch.double, requires_grad=True) for _ in range(3)]
    dy = torch.randn(v.shape, generator=rng, dtype=v.dtype)

    def run(keys):
        p = ((q @ keys.mT) / 8**0.5).softmax(-1)
        return p, torch.autograd.grad(p @ v, (q, k, v), dy)

    expected = run(k)
    torch.testing.assert_close(run(k - k.mean(-2, keepdim=True)), expected)
    torch.testing.assert_close(run(k - k.mean(-2, keepdim=True).detach()), expected)
    assert not torch.allclose(run(k - k.mean(-1, keepdim=True))[0], expected[0])


@gpu
def test_segmented_pack_and_padding():
    lengths = [33, 0, 1, 127, 4096, 0]
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    rng = torch.Generator(device="cuda").manual_seed(311)
    x = torch.randn(sum(lengths), 24, 64, dtype=torch.bfloat16, device="cuda", generator=rng)[:, 8:16]
    x[:33] = (x[:33].float() + 16).bfloat16()
    x[33] = 256
    mu = means(x, cu)
    parts = x.float().split(lengths)
    expected = torch.stack(
        [p.mean(0) if len(p) else torch.zeros_like(x[0], dtype=torch.float32) for p in parts]
    )
    torch.testing.assert_close(mu, expected)
    for centers in (mu, mu[:1]):
        shifted = [p - c for p, c in zip(parts, centers.expand_as(mu), strict=True) if len(p)]
        y, _ = center(x, cu, 4096, centers, pack=False)
        torch.testing.assert_close(y, torch.cat(shifted).bfloat16(), rtol=0, atol=0)
        values, codes = center(x, cu, 4096, centers)
        restored = values.float() * (codes.int() << 23).view(torch.float32).repeat_interleave(32, -1)
        ref = torch.cat([quantize(p.transpose(0, 1)).transpose(0, 1) for p in shifted])
        torch.testing.assert_close(restored, ref, rtol=0, atol=0)


@gpu
def test_centered_backward_and_zero_control():
    rng = torch.Generator(device="cuda").manual_seed(314)
    q, k, v, dy = [
        torch.randn(159, 8, 64, device="cuda", dtype=torch.bfloat16, generator=rng) for _ in range(4)
    ]
    for t in (q, k, v):
        t.requires_grad_()
    cu = torch.tensor([0, 31, 31, 159], device="cuda", dtype=torch.int32)
    base = attention("panels", q, k, v, cu, 128)
    zero = Policy("mx", torch.zeros(1, 8, 64, device="cuda"))(q, k, v, cu, 128)
    torch.testing.assert_close(zero, base, rtol=0, atol=0)
    y = Policy("mx")(q, k, v, cu, 128)
    projected = Policy("mx", project=True)(q, k, v, cu, 128)
    torch.testing.assert_close(y, projected, rtol=0, atol=0)
    grads = torch.autograd.grad(y, (q, k, v), dy)
    projected_grads = torch.autograd.grad(projected, (q, k, v), dy)
    dk = torch.cat([(p - p.mean(0)).bfloat16() for p in grads[1].float().split([31, 128])])
    torch.testing.assert_close(projected_grads[1], dk, rtol=0, atol=0)
    torch.testing.assert_close(projected_grads[2], grads[2], rtol=0, atol=0)
    assert (projected_grads[0] - grads[0]).float().norm() < 0.001 * grads[0].float().norm()
