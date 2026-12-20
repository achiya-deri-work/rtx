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
def test_fused_repair_exact_with_changing_quotas(n, e, k):
    from rtx._routing_hard import prepare_quota
    from tests.test_routing_quota_cached import _execute, _inputs, _oracle

    stages = prepare_quota(n * k, e, "cuda", k, True, 8, 128, True)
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
