"""Gradients and scope of the experimental learned logit policies."""

import math

import pytest
import torch

from benchmarks.train_router_condition import KEYS, transform


@pytest.mark.parametrize("mode", KEYS[1:])
def test_scope_and_gradients(mode):
    g = torch.Generator().manual_seed(741)
    x = torch.randn(1024, 32, generator=g, requires_grad=True)
    s = torch.tensor(-0.5 * math.log(64), requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    actual = transform(x, s, b, mode, 64)
    expected = transform(x[:512], s, b, mode, 64)
    torch.testing.assert_close(actual[:512], expected, rtol=0, atol=0)
    actual[:512].square().mean().backward()
    for t in x, s, b:
        assert torch.isfinite(t.grad).all() and bool(t.grad.abs().max() > 0)
    assert not x.grad[512:].any()
    if mode == "center" or mode == "expert":
        torch.testing.assert_close(actual, transform(x + 5, s, b, mode, 64))
    z = torch.zeros_like(x, requires_grad=True)
    out = transform(z, s, b, mode, 64)
    torch.testing.assert_close(
        out, torch.full_like(z, -math.log1p(math.exp(2 if mode == "offset" else 0)))
    )
    (out * x.detach()).sum().backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().max() > 0


@pytest.mark.parametrize("mode", KEYS[1:])
def test_gates_train_scale_after_transport(mode):
    from rtx._routing_sequence import reference_transport

    g = torch.Generator().manual_seed(741)
    x = torch.randn(512, 32, generator=g) * 8
    s = torch.tensor(-0.5 * math.log(64), requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    def objective(scale, bias):
        scores = transform(x, scale, bias, mode, 64)
        transport = reference_transport(scores, 512, 4, 5)
        # Hold the integer assignment constant for the gradient check.
        return (transport[:, :4].softmax(1) * target).sum()

    target = torch.randn(512, 4, generator=g)
    value = objective(s, b)
    value.backward()
    with torch.no_grad():
        for v in (s, b):
            assert torch.isfinite(v.grad) and abs(v.grad) > 1e-5
            delta = 0.005
            ds = delta if v is s else 0
            db = delta if v is b else 0
            num = (objective(s + ds, b + db) - objective(s - ds, b - db)) / (2 * delta)
            torch.testing.assert_close(v.grad, num, rtol=0.01, atol=0.001)


def test_experimental_affinity_matches_trained_offset():
    from benchmarks.train_router_condition import affinity
    from rtx.experimental_parallel_qb import _shifted_affinity
    from rtx.routing import BalancedRouter

    router = BalancedRouter(
        64, 128, top_k=4, affinity_precision="bf16_fp32", autotune="off"
    )
    g = torch.Generator().manual_seed(741)
    with torch.no_grad():
        router.projection_weight.normal_(std=0.02, generator=g)
        router.score_bias.fill_(-0.31)
        router.logit_scale.add_(0.3)
    x = torch.randn(64, 64, dtype=torch.bfloat16, generator=g, requires_grad=True)
    v = torch.randn(64, 128, generator=g)
    params = (x, *router.parameters())

    def evaluate(fn):
        y = fn(router, x)
        return (y, *torch.autograd.grad(y, params, v))

    expected = evaluate(affinity("offset_one"))
    actual = evaluate(_shifted_affinity)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
