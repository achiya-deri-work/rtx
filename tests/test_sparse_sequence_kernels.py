"""Schedule guards and numerical checks for 2× and 4× sparse training."""

import pytest
import torch

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_training_schedules():
    from rtx import _mxfp8_cute as mx
    from rtx._moe_execution import layout, plan
    from rtx._nvfp4_moe import _config, _striped_backward
    from rtx._rms_residual import _grad_rows
    from rtx.autotune._cute_panels import _distinct_trials, candidates

    assert _grad_rows(7680) == _grad_rows(15359) == 4
    for n, c in ((15360, 1024), (30720, 2048), (30720, 2176)):
        assert _grad_rows(n) == 16
        shape = n, 768, 60, c, 4, 256
        assert _striped_backward(*shape)
        key = layout(shape, _config(4), "nvfp4_backward_striped")[0]
        builder = plan(key)[0]
        symbols = [name for _, name, _, _ in builder.steps]
        if n * 4 == 60 * c:
            assert "compile_route_panels" in symbols
            assert "compile_prepare" not in symbols
        else:
            assert symbols.index("compile_route_from_index") < symbols.index("compile_prepare")
        assert symbols[-3 if c == 1024 else -1] == "compile_token_reduce"
        rebuilt = layout(shape, _config(4), "nvfp4_backward_striped_recompute")[0]
        assert rebuilt != key
        for old, new in zip(builder.steps, plan(rebuilt)[0].steps, strict=True):
            module, symbol, params, buffers = old
            if symbol == "compile_derivative":
                assert params[-1] is False
                assert new == (module, symbol, (*params[:-1], True), buffers)
            else:
                assert new == old
        args = dict(hq=12, hk=12, bound=512, batch=n // 512)
        seed = mx.native_plan(64, True, **args)
        assert mx.BWD[seed.backward].raster == 3
        assert mx.BWD[seed.backward].stage_stats
        assert mx.BWD[seed.backward].reload_mask == 6
        plans = candidates(True, **args)
        assert plans[1] == seed
        assert seed._replace(backward=32) in plans
        assert list(_distinct_trials([1, 2], plans, False, n // 512, staged=False)) == [1]
        assert list(_distinct_trials([1, 2], plans, False, n // 512)) == [1, 2]
        assert seed._replace(backward=31) in plans
        assert mx.native_plan(64, True, hq=12, hk=12) in plans
        for d, opts in ((128, {}), (64, {"causal": True}), (64, {"hk": 4}),
                        (64, {"bound": 1024}), (64, {"batch": 15})):
            other = mx.native_plan(d, True, **(args | opts))
            assert mx.BWD[other.backward].raster not in (2, 3)
    assert not _striped_backward(7680, 768, 60, 512, 4, 256)
    assert not _striped_backward(15360, 768, 60, 1024, 4, 128)


@gpu
@pytest.mark.parametrize("batch,heads", [(30,12), (60,12), (50,16)])
def test_staged_statistics(batch, heads, monkeypatch):
    from rtx import _mxfp8_cute as mx
    from rtx.kernels import mx_attention_cute as kernel
    from rtx.kernels.qk_mxfp8_projection import dgrad_zero_dq

    torch.manual_seed(844)
    n = batch * 512
    plan = mx.native_plan(64, hq=heads, hk=heads, bound=512, batch=batch)
    cu = torch.arange(0, n + 1, 512, dtype=torch.int32, device="cuda")

    def bf(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = bf(n, 3 * heads, 64).chunk(3, 1)
    angle = torch.randn(n, 32, device="cuda")
    tables = [
        torch.ones(2, 1, 64, device="cuda"),
        torch.zeros(heads, 1, 1, device="cuda"),
        angle.sin(),
        angle.cos(),
    ]
    o, mxs, inv, scales, *pack = mx._forward(
        q, k, v, cu, 512, 0, False, tables, 1e-5, list(plan), None, 0, True
    )
    y, ys, delta, dq = dgrad_zero_dq(bf(n, heads * 64), bf(heads * 64, heads * 64) * 0.02, o, cu, 512, True, scales)
    args = [*pack[:6], cu, mxs, inv, y.view(torch.uint8), ys, delta, dq]

    def run(index):
        dq.zero_()
        kv = torch.empty(n, 3 * heads, 64, dtype=torch.bfloat16, device="cuda")
        op = kernel.Backward(heads, 64, False, 0, hq=heads, combined=True, **mx.BWD[index]._asdict())
        kernel.launch(op, n, 512, batch, *args, kv, kv)
        return dq.clone(), kv[:, heads:]

    ref, kv = run(32)
    grad, got = run(plan.backward)
    assert torch.equal(kv, got)
    # FP32 dQ atomics may land in a different order.
    assert (grad - ref).norm() < 1e-6 * ref.norm()

    # Exercise all four bytes of the scale register independently. Random
    # normalized inputs often give adjacent 32-token squares the same code.
    tile = torch.arange(n // 32, device="cuda")[:, None, None]
    for scale, offsets in ((args[1], (0, 1)), (args[10], (2, 3))):
        codes = scale.view(torch.uint8).view(n // 32, 32, heads, 2)
        shift = (tile + torch.tensor(offsets, device="cuda")) % 4
        codes.copy_(codes[:, :1].int() - shift[:, None])
    ref, kv = run(32)
    grad, got = run(plan.backward)
    assert torch.equal(kv, got)
    assert (grad - ref).norm() < 1e-6 * ref.norm()

    seen = []

    def record(op, *unused):
        seen.append(op)
        return lambda *args: None

    monkeypatch.setattr(kernel, "_compile", record)
    op = kernel.Backward(heads, 64, False, 0, hq=heads, **mx.BWD[plan.backward]._asdict())
    kernel.launch(op, n, 512, batch, *args)
    assert seen[-1].stage_stats
    kernel.launch(op, n - 1, 512, batch, *args)
    assert not seen[-1].stage_stats and not seen[-1].full
    for field in (7, 8, 11):
        sliced = args.copy()
        sliced[field] = args[field].view(-1)[2:]
        kernel.launch(op, n, 512, batch, *sliced)
        assert not seen[-1].stage_stats and seen[-1].prefetch_stats


@gpu
@pytest.mark.parametrize("slots", [1024, 2048])
def test_expert_panel_pack(slots):
    from rtx.kernels.mxfp8_moe_saved import compile_prepare
    from rtx.kernels.nvfp4_moe_backward import compile_route_from_index, compile_route_panels

    torch.manual_seed(844)
    n, e, d, k = slots * 15, 60, 768, 4
    x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(n, d, device="cuda")
    saved = torch.randn(e * slots, d, device="cuda", dtype=torch.bfloat16)
    inverse = torch.randperm(e * slots, device="cuda").view(n, k)
    ids = (inverse.flatten().argsort() // k).view(e, slots)
    # Include invalid and nonreciprocal slots on both sides of panel boundaries.
    ids[:, 255::256] = -1
    ids[:, ::256] = n
    inverse[::101, 0] = -1
    index = torch.empty_like(ids, dtype=torch.int32)
    weights = torch.rand(e, slots, device="cuda")
    dr = torch.empty_like(weights)
    size = e * slots * d
    expected = [torch.empty(length, device="cuda", dtype=torch.uint8) for length in (size, size // 32) * 3]
    route = compile_route_from_index(e, d, slots, slots, n, k, 128)
    pack = compile_prepare(n, d, e, slots, k, slots, False, reuse_index=True, stripe=4)
    route(dy, index, saved, dr, ids, inverse)
    pack(x, dy, ids, inverse, weights, index, *expected)
    got = [t.bitwise_not() for t in expected]
    checked, dots = torch.full_like(index, -2), torch.full_like(dr, float("nan"))
    panels = compile_route_panels(n, d, e, slots, k)
    panels(x, dy, ids, inverse, weights, checked, saved, dots, *got)
    assert torch.equal(index, checked)
    assert torch.equal(dr, dots)
    for a, b in zip(got, expected, strict=True):
        assert torch.equal(a, b)


@gpu
def test_striped_backward_with_padding():
    from rtx._nvfp4_moe import _config, _run

    # A smaller analog of the variable-group arm with unused physical slots.
    n, d, e, c, k, h = shape = (480, 768, 8, 256, 4, 256)
    torch.manual_seed(843)
    order = torch.randperm(n, device="cuda")
    ids = torch.full((e, c), -1, device="cuda", dtype=torch.long)
    ids[:, :n // 2] = order.view(2, -1).repeat_interleave(k, 0)
    inverse = (order.argsort() // (n // 2) * k * c + order.argsort() % (n // 2))[:, None]
    inverse = inverse + torch.arange(k, device="cuda")[None] * c

    def bf(*size):
        return torch.randn(*size, dtype=torch.bfloat16, device="cuda")

    args = [
        bf(n, d), bf(e * 2 * h, d), bf(e * d, h), ids,
        torch.rand(e, c, device="cuda"), inverse, torch.randn(n, d, device="cuda"),
        bf(e * c, 2 * h), bf(e * c, h), bf(e * c, d),
    ]
    base = _run(shape, _config(k), "nvfp4_backward", args)
    striped = _run(shape, _config(k), "nvfp4_backward_striped", args)
    for expected, got in zip(base, striped, strict=True):
        assert got.isfinite().all() and torch.equal(expected, got)


@gpu
def test_combine_norm_adjoint():
    from rtx._nvfp4_moe import prepared
    from rtx._rms_residual import _backward
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(843)
    n, d, e, h = 512, 768, 8, 256
    route = make_route(n, e, 4, "cuda")
    weights = route.route_weights.requires_grad_()
    x, gu, down, skip = [
        (torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
        for shape in ((n, d), (e, 2 * h, d), (e, d, h), (n, d))
    ]
    gain = torch.rand(d, device="cuda", requires_grad=True)
    inputs = (x, gu, down, weights)
    branch = prepared(x, gu, down, route)
    with pytest.raises(ValueError, match="eps"):
        prepared(x, gu, down, route, residual_norm=(skip, gain, 1e-4))
    z, y = prepared(x, gu, down, route, residual_norm=(skip, gain, 1e-5))
    inv = z.grad_fn.saved_tensors[-1]
    assert torch.equal(z, (skip.float() + branch).bfloat16())
    expected_inv = (z.float().square().mean(1, keepdim=True) + 1e-5).rsqrt()
    torch.testing.assert_close(inv, expected_inv, atol=1e-6, rtol=1e-6)
    assert (y != (z.float() * expected_inv * gain).bfloat16()).float().mean() < 0.0002

    bypass, dy = torch.randn_like(z), torch.randn_like(y)
    with torch.no_grad():
        dx, partial, expert = _backward(z, gain, inv, dy, bypass, True, 4, 4)
    assert expert.dtype == torch.float32
    ref = torch.autograd.grad(branch, inputs, expert)
    grads = torch.autograd.grad((z, y), (*inputs, skip, gain), (bypass, dy))
    for got, expected in zip(grads, (*ref, dx, partial.sum(0)), strict=True):
        assert got.isfinite().all() and torch.equal(got, expected)


@gpu
def test_restored_output_and_head_first_backward(monkeypatch):
    from rtx import _mxfp8_cute as mx
    from rtx._mxfp8_cute_projected import projected_cute
    from rtx.kernels.qk_mxfp8_output import restore_output
    from tests.test_mxfp8_cute import compare

    torch.manual_seed(843)
    # A short ragged batch and an empty sequence exercise the new grid axes.
    sizes = [512, 0, 173, 1, 127, 256] * 5
    n = sum(sizes)
    cu = torch.tensor([0, *sizes], device="cuda").cumsum(0, dtype=torch.int32)
    qkv = torch.randn(n, 36, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    proj = torch.randn(768, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gain = torch.zeros(12, 1, 1, device="cuda", requires_grad=True)
    affine = torch.ones(2, 1, 64, device="cuda", requires_grad=True)
    angles = torch.randn(n, 32, device="cuda")
    dy = torch.randn(n, 768, device="cuda", dtype=torch.bfloat16)

    def run(restore):
        y = projected_cute(
            qkv, None, None, proj, affine, gain, angles.sin(), angles.cos(), cu,
            512, False, 1e-5, None, (0, True, restore, restore), None, 0, None, None,
        )
        if restore:
            saved = y.grad_fn.saved_tensors
            out = restore_output(saved[8], saved[3])
            ref = torch.mm(dy.T, out.flatten(1), out_dtype=torch.float32).bfloat16()
        grads = torch.autograd.grad(y, (qkv, proj, affine, gain), dy)
        if restore:
            assert torch.equal(grads[1], ref)
        return (y, *grads)

    restored = run(True)
    baseline = mx.native_plan(64, hq=12, hk=12)
    monkeypatch.setattr(mx, "native_plan", lambda *args, **kwargs: baseline)
    compare(restored, run(False))


@gpu
def test_combine_norm_storage_offsets_and_invalid_slots():
    from rtx._rms_residual import _combine_norm

    torch.manual_seed(843)
    n, d = 32, 768

    def offset(rows, dtype):
        return torch.randn(rows * d + 1, dtype=dtype, device="cuda")[1:].view(rows, d)

    source = offset(128, torch.bfloat16)
    skip = offset(n, torch.bfloat16)
    gain = offset(1, torch.float32).flatten()
    weights = torch.full((4, n), 0.25, device="cuda")
    inverse = torch.randperm(4 * n, device="cuda").view(n, 4)
    inverse[0] = -1
    inverse[1, 2] = weights.numel()
    inputs = source, inverse, weights, skip, gain
    torch.library.opcheck(_combine_norm, inputs)
    z, y, inv = _combine_norm(*inputs)
    valid = (inverse >= 0) & (inverse < weights.numel())
    rows = source[inverse.clamp(0, weights.numel() - 1)].float()
    expected = (skip.float() + (rows * valid[..., None]).sum(1) * 0.25).bfloat16()
    assert torch.equal(z, expected)
    assert y.isfinite().all() and inv.isfinite().all()
    with pytest.raises(ValueError, match="D768"):
        _combine_norm(source, inverse[:, :3].contiguous(), weights, skip, gain)


@gpu
def test_ordered_combine_norm():
    from rtx._rms_residual import _combine_norm

    # Mirror the D768 reduction tree using ordinary Torch ops. This checks
    # FP32 inverse bits even where the BF16 normalized output would hide drift.
    torch.manual_seed(824)
    n = 256
    source = torch.randn(4 * n, 768, device="cuda", dtype=torch.bfloat16)
    inverse = torch.randperm(4 * n, device="cuda").view(n, 4)
    weights = torch.full((4, n), 0.25, device="cuda")
    skip = torch.randn_like(source[:n])
    gain = torch.randn(768, device="cuda")
    z, y, inv = _combine_norm(source, inverse, weights, skip, gain, True)
    update = torch.zeros_like(skip, dtype=torch.float32)
    for i in range(4):
        update.add_(source[inverse[:, i]].float(), alpha=0.25)
    expected = (skip.float() + update).bfloat16()
    assert torch.equal(z, expected)
    sq = expected.float().square().view(n, 3, 32, 8)
    p = sq[..., ::4] + sq[..., 2::4]
    q = sq[..., 1::4] + sq[..., 3::4]

    def tree(t):
        v = t[..., 0] + t[..., 1]
        return (v[:, 0] + v[:, 1]) + v[:, 2]

    sums = tree(p) + tree(q)
    for half in (16, 8, 4, 2, 1):
        sums = sums[:, :half] + sums[:, half:]
    expected_inv = torch.addcmul(
        torch.full_like(sums, 1e-5), sums, torch.full_like(sums, 1 / 768)
    ).rsqrt()
    assert torch.equal(inv, expected_inv)
    assert torch.equal(y, (expected.float() * expected_inv * gain).bfloat16())


@gpu
@pytest.mark.parametrize("n", (15360, 30720))
def test_long_residual_gradient(n):
    from rtx._rms_residual import _backward, _grad_rows

    torch.manual_seed(844)
    x, dy, skip = torch.randn((3, n, 768), device="cuda", dtype=torch.bfloat16)
    gain = torch.randn(768, device="cuda")
    inv = torch.rsqrt(x.float().square().mean(1) + 1e-5)
    for branch in (True, False):
        args = x, gain, inv, dy, skip, branch
        dx, partial, expert = _backward(*args, 4, 4)
        new_dx, new_partial, new_expert = _backward(*args, _grad_rows(n), 4)
        assert new_partial.numel() * 4 == partial.numel()
        assert torch.equal(new_dx, dx)
        assert torch.equal(new_expert, expert)
        # The longer FP32 accumulation changes only the gain reduction tree.
        ref = partial.sum(0)
        assert (new_partial.sum(0) - ref).norm() < 1e-6 * ref.norm()


@gpu
@pytest.mark.parametrize("groups", (2, 4))
def test_direct_quota_bins(groups):
    from rtx._routing_hard import prepare_quota, quota_apply
    from tests.test_routing_quota_cached import _inputs, _oracle

    n, k, e = 7680 * groups, 4, 60 * groups
    assert len(prepare_quota(n * k, e, "cuda", k, True, 4, 256, True)) == 5
    inputs = _inputs(n, k, e)

    def run():
        return quota_apply(*inputs, True, 4, 256, True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
        # Several simultaneous overflows exercise both independent allocation
        # cursors. Replay with fewer proposals to detect stale scratch.
        for active in (None, n * k, 4 * 2049, 4 * 2048, 0):
            if active is not None:
                src, dst, gain, surplus, deficit, _, loads, _ = inputs
                src.copy_(torch.arange(n * k, device="cuda") % 4)
                dst.copy_(src + 4)
                gain.fill_(-torch.inf)
                gain[:active] = 0.0
                loads.fill_(0)
                loads[:4] = n
                surplus.copy_((loads - 512).clamp_min(0))
                deficit.copy_((512 - loads).clamp_min(0))
            graph.replay()
            torch.testing.assert_close(outputs, _oracle(inputs)[:3], atol=0, rtol=0)
        # An overflowing target bin can accept every proposal. In that
        # case the final stage needs its tail even without radix selection.
        gain.fill_(-torch.inf)
        gain[:4 * 2049] = 0.0
        deficit[4:8] = 2049
        graph.replay()
        torch.testing.assert_close(outputs, _oracle(inputs)[:3], atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)
