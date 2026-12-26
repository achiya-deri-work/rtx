"""Exactness checks for the packed encoder and balanced expert schedules."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")


@cuda
@pytest.mark.parametrize("tokens", [4096, 7680, 7681])
def test_packed_output_dw_matches_original_reduction(tokens):
    from rtx.kernels.qk_mxfp8_output import _project, output_linear

    torch.manual_seed(841)
    data = torch.randn(tokens, 12, 64, device="cuda")
    payload = data.to(torch.float8_e4m3fn).view(torch.uint8)
    codes = torch.randint(110, 128, (tokens, 12, 2), device="cuda", dtype=torch.uint8)
    dy = torch.randn(tokens, 768, device="cuda", dtype=torch.bfloat16)
    expected = dy.new_empty(768, 768)
    _project[(12, 24)](
        payload,
        codes,
        None,
        dy,
        expected,
        None,
        tokens,
        768,
        768,
        True,
        64,
        32,
        64,
        num_warps=4,
        num_stages=4,
    )
    actual = output_linear(payload, codes, None, dy, True)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@cuda
@pytest.mark.parametrize("n,e,k", [(7680, 60, 4), (3, 130, 1)])
@pytest.mark.parametrize("threads,items", [(128, 8), (256, 4)])
def test_fused_repair_exact_with_changing_quotas(n, e, k, threads, items):
    from rtx._routing_hard import prepare_quota
    from tests.test_routing_quota_cached import _execute, _inputs, _oracle

    stages = prepare_quota(n * k, e, "cuda", k, True, items, threads, True)
    assert len(stages) == 10
    for overflow in (False, True):
        if n == 3:
            src = torch.full((n,), 128, device="cuda", dtype=torch.int64)
            dst = src + 1
            loads = torch.bincount(src, minlength=e)
            deficit = torch.zeros_like(loads)
            deficit[129] = 2
            inputs = (
                src,
                dst,
                torch.rand(n, device="cuda"),
                loads,
                deficit,
                torch.zeros_like(src).view(n, k),
                loads,
                src.new_zeros(()),
            )
        else:
            inputs = _inputs(n, k, e, overflow)
        for tied in (False, True):
            if tied:
                inputs[2].zero_()
            # The target mask is now consumed in registers.
            actual = _execute(stages, inputs)[:4]
            expected = _oracle(inputs)[:4]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cuda
def test_wide_column_selection_matches_sorted_keys():
    from rtx._routing_hard import quantile

    for n, rank in [(7680, 512), (8191, 0), (1027, 1026)]:
        x = torch.randn(n, 60, device="cuda")
        x[:, 0] = 0
        x[:, 1].round_()
        x[0, 2] = torch.inf
        x[1, 3] = -torch.inf
        expected = x.sort(0, descending=True).values[rank]
        torch.testing.assert_close(
            quantile(x, rank, 1024, True), expected, rtol=0, atol=0
        )


@cuda
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_early_route_gradient_matches_original(activation):
    from rtx._nvfp4_moe import _config, _run, prepared
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(841)
    with torch.cuda.stream(torch.cuda.Stream()):
        n, d, e, c, k, h = 1023, 768, 8, 512, 4, 256
        route = make_route(n, e, k, "cuda")
        route.route_weights.requires_grad_()
        x, gu, down = [
            (
                torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
            ).requires_grad_()
            for shape in ((n, d), (e, 2 * h, d), (e, d, h))
        ]
        dy = torch.randn_like(x, dtype=torch.float32)
        y = prepared(x, gu, down, route, activation=activation)
        pre, product, out = y.grad_fn.saved_tensors[-3:]
        args = [
            x,
            gu.flatten(0, 1),
            down.flatten(0, 1),
            route.expert_ids,
            route.route_weights,
            route.inverse,
            dy,
            pre.flatten(0, 1),
            product.flatten(0, 1),
            out,
        ]
        phase = "nvfp4_backward_situ" if activation == "situ" else "nvfp4_backward"
        assert y.grad_fn.phase == phase + "_local"
        with torch.no_grad():
            expected = _run((n, d, e, c, k, h), _config(k), phase, args)
        actual = torch.autograd.grad(y, (x, gu, down, route.route_weights), dy)
        for ref, value in zip(expected, actual, strict=True):
            torch.testing.assert_close(value, ref.view_as(value), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("e", [16, 17, 24, 31, 32, 33, 60, 64, 65, 96, 127, 128])
def test_early_four_keeps_masked_pool_tie_order(e):
    from rtx._routing_topk import _select_row, repair_four

    torch.manual_seed(841)
    n = 513
    scores = torch.randint(-2, 3, (n, e), device="cuda").float()
    current = torch.rand_like(scores).topk(4).indices
    tie = torch.zeros_like(scores)
    tie[::2].uniform_(0, 1e-6)
    for eligible in (0, 1, 4, 15, 16, 20, e):
        deficit = (torch.randperm(e, device="cuda") < eligible).long()
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, current, True)
        masked = (scores + tie).masked_fill(mask | (deficit == 0), -torch.inf)
        expected, ids = _select_row(masked, 16, True)
        actual_ids, values = repair_four(scores, tie, current, deficit)
        assert torch.equal(actual_ids, ids[:, :4])
        assert torch.equal(values, expected[:, :4])


@cuda
@pytest.mark.parametrize("experts", [16, 24, 32])
def test_single_stripe_repair_matches_split_at_phase_boundary(experts):
    from rtx._routing_hard import _repair_step_fused

    # Deliberately collapse the assignments to four experts. Ties and fully
    # masked targets exercise the same pool ordering as the split schedule.
    n = 48 * experts
    ids = torch.arange(4, device="cuda").repeat(n, 1)
    loads = torch.zeros(experts, dtype=torch.int64, device="cuda")
    loads[:4] = n
    tokens = torch.arange(n, device="cuda")[:, None]
    scores = ((tokens + torch.arange(experts, device="cuda")) % 3).float()
    scores[::2] = 0
    tie = torch.zeros_like(scores)
    phase = torch.tensor(15, device="cuda")
    for stage in ("early", "late"):
        inputs = scores, tie, ids, loads, phase, tokens
        options = {
            "stage": stage,
            "native_topk": True,
            "cache_items": 4,
            "threads": 256,
            "early_exit": True,
        }
        expected = _repair_step_fused(*inputs, **options)
        actual = _repair_step_fused(*inputs, narrow_repair=True, **options)
        for x, y in zip(actual, expected, strict=True):
            assert torch.equal(x, y)
        ids, loads, phase = actual


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_prepare_matches_per_tile_with_invalid_slots(dtype):
    from rtx.kernels.mxfp8_moe_saved import Prepare, compile_prepare
    from rtx.kernels.mxfp8_saved import launch

    torch.manual_seed(841)
    n, d, e, c, k = 1024, 768, 8, 512, 4
    ids = torch.arange(n, device="cuda").repeat(k)
    inverse = torch.arange(e * c, device="cuda").reshape(k, n).T.contiguous()
    weights = torch.rand(e * c, device="cuda")
    x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x, dtype=dtype)
    # Missing membership, negative sentinels and out-of-range token IDs.
    inverse[1, 0] = -1
    ids[2] = -1
    ids[3] = n
    inputs = (x, dy, ids, inverse, weights)
    index = torch.empty(e * c, device="cuda", dtype=torch.int32)
    outputs = [index] + [
        torch.empty(e * c * d // size, dtype=torch.uint8, device="cuda")
        for size in (1, 32) * 3
    ]
    launch(Prepare(n, e, c, k, False, 2), c, d, *inputs, *outputs)
    expected = [t.clone() for t in outputs]
    for t in outputs:
        t.fill_(127)
    from rtx.kernels.nvfp4_moe_backward import compile_route_from_index

    saved = torch.randn(e * c, d, device="cuda", dtype=torch.bfloat16)
    dr = torch.empty_like(weights)
    ref = torch.empty_like(dr)
    compile_route_from_index(e, d, c, c)(dy, expected[0], saved, ref)
    compile_route_from_index(e, d, c, c, n, k)(dy, index, saved, dr, ids, inverse)
    assert torch.equal(dr, ref)
    compile_prepare(n, d, e, c, k, c, False, reuse_index=True)(*inputs, *outputs)
    assert all(torch.equal(t, r) for t, r in zip(outputs, expected, strict=True))
    assert index[1:4].tolist() == [-1, -1, -1]
