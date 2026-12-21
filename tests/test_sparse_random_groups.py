"""Dynamic hard pools on top of per-sequence transport."""

import pytest
import torch

from benchmarks.sparse_random_groups import (
    CAPACITY, LENGTH, MULTIPLE, PATTERNS, ROWS, SAMPLES, compact_layout, expand_layout,
    route, schedule,
)
from rtx._routing_sequence import reference_transport
from rtx.routing import BalancedRouter, RoutingKernelConfig


def test_stratified_layout():
    entries = schedule(843, 21)
    assert entries == schedule(843, 21)
    expected = sorted(sorted(s) for s in PATTERNS)
    for start in (0, 10):
        assert sorted(sorted(s) for s, _ in entries[start:start + 10]) == expected
    for sizes, order in entries:
        cu, slots, group, local, mapping = expand_layout(torch.from_numpy(compact_layout(sizes, order)))
        assert torch.equal(cu, slots * MULTIPLE)
        assert cu[-1] <= ROWS
        assert (cu[len(sizes):] == cu[-1]).all()
        assert torch.equal(local + cu[group], torch.arange(ROWS))
        idx = torch.arange(SAMPLES * LENGTH).view(SAMPLES, LENGTH)[order]
        assert torch.equal(mapping[mapping >= 0], idx.flatten())
        for i, size in enumerate(sizes):
            a, b = int(cu[i]), int(cu[i + 1])
            assert size * LENGTH <= b - a < size * LENGTH + MULTIPLE
            assert (group[a:b] == i).all()
            assert (mapping[a + size * LENGTH:b] == -1).all()
    with pytest.raises(ValueError):
        compact_layout([60], [0] * 60)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX required")
def test_segmented_prices():
    from rtx._routing_hard import quantile, warp_quantile
    from rtx._routing_sequence import segmented_qb

    torch.manual_seed(1221)
    x = torch.randn(ROWS, 60, device="cuda").round_()
    prices = torch.randn(60, 60, device="cuda").round_()
    for sizes in ([6, 7, 1, 46], [60], [1] * 60):
        compact = compact_layout(sizes, range(SAMPLES))
        cu, _, group, _, _ = expand_layout(torch.from_numpy(compact).cuda())
        actual = segmented_qb(x, prices, cu, group, 4, 128)
        expected = torch.zeros_like(actual)
        margins = x - prices[group]
        values = x - warp_quantile(margins, 4, 128)[:, None]
        starts = cu.tolist()
        for i in range(len(sizes)):
            block = values[starts[i]:starts[i + 1]]
            expected[i] = quantile(block, len(block) // MULTIPLE, 1024, True)
        assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX required")
def test_randomized_graph_and_adjoint():
    config = RoutingKernelConfig(
        qb_backend="native_warp_wide", metadata_backend="cute", packed_row_backend="warp",
        quota_cache_items=4, quota_threads=256, quota_early_exit=True,
        packed_repair_backend="split_warp",
    )
    torch.manual_seed(843)
    with torch.cuda.stream(torch.cuda.Stream()):
        router = BalancedRouter(32, 60, top_k=4, config=config, device="cuda", dtype=torch.float32)
        torch.nn.init.normal_(router.projection_weight)
        x = torch.randn(30720, 32, device="cuda", requires_grad=True)
        factor = torch.randn(30720, 60, device="cuda")
        run = torch.compile(lambda z, layout: route(router, z, layout), fullgraph=True,
                            dynamic=False, options={"triton.cudagraphs": False})
        for sizes, order in schedule(843, 10):
            layout = expand_layout(torch.from_numpy(compact_layout(sizes, order)).cuda())
            ids, w, inv = run(x, layout)
            assert w.shape == (60, CAPACITY)
            assert (ids.flatten()[inv] == torch.arange(len(x), device="cuda")[:, None]).all()
            choices = inv // CAPACITY
            assert (choices.sort(1).values.diff(dim=1) > 0).all()
            assert w.count_nonzero() == len(x) * 4
            weights = w.flatten()[inv]
            for i, part in enumerate(choices.view(60, LENGTH, 4)[order].split(sizes)):
                cap = layout[1][i + 1] - layout[1][i]
                assert torch.bincount(part.flatten(), minlength=60).max() <= cap
            ref = reference_transport(router.log_affinities(x), LENGTH, 4, router.sinkhorn_iterations)
            expected = ref.gather(1, choices).softmax(1)
            torch.testing.assert_close(weights, expected, atol=4e-6, rtol=2e-5)
            grad = factor.gather(1, choices)
            actual_dx, = torch.autograd.grad(weights, x, grad)
            ref_dx, = torch.autograd.grad(expected, x, grad)
            torch.testing.assert_close(actual_dx, ref_dx, rtol=1e-4, atol=5e-6)
