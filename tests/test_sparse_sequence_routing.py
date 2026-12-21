"""The soft balancing scope can be smaller than the integral hard quota pool."""

import pytest
import torch
from dataclasses import replace

from rtx._routing_sequence import _Transport, group_size, reference_transport, route
from rtx.routing import BalancedRouter, RoutingKernelConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX required")
CONFIG = RoutingKernelConfig(
    qb_backend="native_warp_wide", metadata_backend="cute", packed_row_backend="warp",
    quota_cache_items=4, quota_threads=256, quota_early_exit=True,
    packed_repair_backend="split_warp",
)


def test_minimal_sequence_group():
    for length, e, k, count in [(512, 60, 4, 15), (4, 6, 2, 3), (512, 64, 4, 1)]:
        assert group_size(length, e, k) == count
        assert count * length * k % e == 0
        assert all(i * length * k % e for i in range(1, count))


def test_sequence_transport_fractional_and_isolated():
    x = torch.randn(1024, 60, dtype=torch.float64, requires_grad=True)
    z = reference_transport(x, 512, 4, 5)
    expected = torch.full((2, 60), 512 * 4 / 60, dtype=x.dtype)
    torch.testing.assert_close(z.exp().reshape(2, 512, 60).sum(1), expected)
    z[0, 0].backward()
    assert x.grad[512:].count_nonzero() == 0
    r = BalancedRouter(16, 6, top_k=2, dtype=torch.float32)
    with pytest.raises(ValueError, match="whole number"):
        route(r, torch.randn(16, 16), 4)


@cuda
def test_batched_prices():
    from rtx._routing_hard import quantile

    x = torch.randn(4, 7680, 60, device="cuda")
    x[0].zero_()
    x[1].round_()
    prices = quantile(x, 512, 1024, True)
    expected = torch.stack([quantile(t, 512, 1024, True) for t in x])
    assert torch.equal(prices, expected)


@cuda
def test_pooled_row_cutoffs_and_repair_mask():
    from rtx._routing_hard import warp_quantile
    from rtx._routing_sequence import qb_rows
    from rtx._routing_topk import repair_four

    torch.manual_seed(842)
    rows, groups, e = 513, 4, 60
    x = torch.randn(groups, rows, e, device="cuda").round_()
    prices = torch.randn(groups, e, device="cuda").round_()
    cutoff = warp_quantile((x - prices[:, None]).flatten(0, 1), 4, 128)
    expected = x.flatten(0, 1) - cutoff[:, None]
    assert torch.equal(qb_rows(x.flatten(0, 1), prices, 4, 128), expected)
    tie = torch.randn(rows, e, device="cuda") * 1e-7
    current = x.topk(4).indices
    offset = torch.arange(groups, device="cuda")[:, None, None] * e
    deficit = torch.randint(0, 2, (groups, e), device="cuda")
    deficit[0].zero_()
    actual = repair_four(x.flatten(0, 1), tie, (current + offset).flatten(0, 1),
                         deficit.flatten(), rows)
    separate = [repair_four(x[i], tie, current[i], deficit[i]) for i in range(groups)]
    for got, parts in zip(actual, zip(*separate, strict=True), strict=True):
        assert torch.equal(got, torch.cat(parts))


@cuda
def test_sequence_transport_and_gradient():
    torch.manual_seed(843)
    x = torch.randn(30720, 60, device="cuda", requires_grad=True)
    g = torch.randn_like(x)
    y, prob = _Transport.apply(x, 512, 4, 5, tuple(CONFIG.to_token()))
    (dx,) = torch.autograd.grad(y, x, g)
    ref = x.detach().double().requires_grad_()
    expected = reference_transport(ref, 512, 4, 5)
    (grad,) = torch.autograd.grad(expected, ref, g.double())
    torch.testing.assert_close(y, expected.float(), atol=6e-6, rtol=2e-6)
    torch.testing.assert_close(dx, grad.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(prob, y.exp())
    assert not prob.requires_grad


@cuda
def test_grouped_routing_graph():
    torch.manual_seed(843)
    with torch.cuda.stream(torch.cuda.Stream()):
        router = BalancedRouter(32, 60, top_k=4, config=CONFIG, device="cuda", dtype=torch.float32)
        torch.nn.init.normal_(router.projection_weight)
        x = torch.randn(30720, 32, device="cuda", requires_grad=True)
        def run(x):
            return route(router, x, 512)
        compiled = torch.compile(run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        ids, w, inv = compiled(x)
        assert ids.shape == w.shape == (60, 2048)
        token = torch.arange(30720, device="cuda")
        assert torch.equal(ids.flatten()[inv], token[:, None].expand_as(inv))
        choices = (inv // 2048).sort().values
        assert (choices.diff() > 0).all()
        assert ((ids // 7680) == (torch.arange(2048, device="cuda") // 512)).all()
        picked = w.flatten()[inv]
        torch.testing.assert_close(picked.sum(1), torch.ones_like(picked[:, 0]))
        (dx,) = torch.autograd.grad(picked[:7680, 0].sum(), x)
        assert torch.isfinite(dx).all() and dx[:7680].abs().max() > 0
        assert dx[7680:].count_nonzero() == 0
        changed = x.detach().clone()
        changed[7680:].normal_()
        _, other, reverse = compiled(changed.requires_grad_())
        assert torch.equal(inv[:7680], reverse[:7680])
        assert torch.equal(w[:, :512], other[:, :512])
        # A slower group can extend the shared repair loop. Finished pools
        # must keep exactly their independently chosen experts and slots.
        for i, sample in enumerate(x.detach().split(7680)):
            separate, local_w, local_inverse = compiled(sample.requires_grad_())
            assert torch.equal(separate + i * 7680, ids[:, i * 512:(i + 1) * 512])
            assert torch.equal(local_w, w[:, i * 512:(i + 1) * 512])
            assert torch.equal(local_inverse // 512, inv[i * 7680:(i + 1) * 7680] // 2048)


@cuda
def test_fixed_path_matches_generic_sequence_plan():
    torch.manual_seed(844)
    with torch.cuda.stream(torch.cuda.Stream()):
        router = BalancedRouter(32, 60, top_k=4, config=CONFIG, device="cuda", dtype=torch.float32)
        torch.nn.init.normal_(router.projection_weight)
        x = torch.randn(30720, 32, device="cuda", requires_grad=True)
        grad = torch.randn(60, 2048, device="cuda")

        def evaluate():
            ids, w, inv = route(router, x, 512)
            return ids, w, inv, torch.autograd.grad(w, x, grad)[0]

        fast = evaluate()
        router.config = replace(CONFIG, qb_backend="native_warp")
        router._refresh_selection_spec()
        from unittest.mock import patch
        with patch("rtx._routing_sequence._cacheable", return_value=False):
            staged = evaluate()
        for actual, expected in zip(fast, staged, strict=True):
            assert torch.equal(actual, expected)
