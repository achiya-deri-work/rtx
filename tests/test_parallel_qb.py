"""Exact eligibility, ties and per-pool movement for the early repair variant."""

import pytest
import torch

from rtx import _routing_hard as hard
from rtx import _routing_reference as ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)


@pytest.mark.parametrize("e", [32, 100, 128])
def test_max_repair(e):
    from benchmarks.repair_max import select

    gen = torch.Generator(device="cuda").manual_seed(813)
    n = 3200 if e == 100 else 1024
    current = torch.rand((n, e), generator=gen, device="cuda").topk(4).indices
    loads = ref.assignment_loads(current, e)
    values = torch.randn((n, e), generator=gen, device="cuda")
    values[:, ::5] = 0
    values[:, ::7] = -0.0
    tie = torch.zeros_like(values)
    tie[:, ::7] = -0.0
    token = torch.arange(n, device="cuda")
    phase = torch.zeros((), device="cuda", dtype=torch.long)
    for x in [values, values.round(), values * 0, values.abs() + 0.5]:
        args = (
            x,
            tie,
            current,
            loads,
            phase,
            token,
            True,
            4,
            256,
            True,
            "early",
            True,
            True,
            True,
        )
        control = hard._repair_step_fused(*args)
        expected = hard.repair_four(x, tie, current, (n * 4 // e - loads).clamp_min(0))
        for threads in (64, 128, 256):
            actual = select(x, tie, current, loads, threads, False, True)
            for a, b in zip(actual, expected, strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

            def early(*v, t=threads):
                return select(*v, t, True, True)

            result = hard._repair_step_fused(*args, early_selector=early)
            for a, b in zip(result, control, strict=True):
                assert torch.equal(a, b)


@pytest.mark.parametrize("e,pools", [(32, 2), (128, 4)])
def test_parallel_assignment(e, pools):
    from benchmarks.parallel_qb import build

    gen = torch.Generator(device="cuda").manual_seed(813)
    x = torch.randn(256 * e, e, device="cuda", generator=gen).softmax(1)
    plan = build(x, pools)
    for _ in range(2):
        x = torch.randn(x.shape, device=x.device, generator=gen).softmax(1)
        actual = plan(x)
        expected = torch.cat(
            [
                ref.balanced_dual_price(block, top_k=4) + i * e
                for i, block in enumerate(x.chunk(pools))
            ]
        )
        assert torch.equal(actual, expected)
        assert (actual.flatten().bincount(minlength=e * pools) == 1024 // pools).all()
        assert ((actual % e).flatten().bincount(minlength=e) == 1024).all()


def test_bounded_qb_tie_after_overflow():
    from benchmarks.parallel_qb import bounded_tie

    def tie(x):
        return x + bounded_tie(*x.shape, device=x.device, magnitude=1e-7)

    x = torch.zeros(65536, 128, device="cuda")
    expected = ref._deterministic_tie_break(*x.shape, device=x.device, magnitude=1e-7)
    assert torch.equal(tie(x), expected)
    assert torch.equal(hard._compile_body(tie, (x,))(x), expected)


@pytest.mark.parametrize("e", [32, 128])
@pytest.mark.parametrize("steps", [3, 1])
def test_parallel_policy_reference(e, monkeypatch, steps):
    from rtx.experimental_parallel_qb import _assign

    old = ref._deterministic_tie_break

    def priority(*args, **kwargs):
        value = old(*args, **kwargs)
        if kwargs["magnitude"] == 1e-6:
            return value * (100000 if e == 32 else 50000)
        return value

    gen = torch.Generator(device="cuda").manual_seed(821)
    x = torch.randn(256 * e, e, generator=gen, device="cuda").softmax(1)
    compiled = torch.compile(
        lambda s: _assign(s, 733, steps), fullgraph=True, dynamic=False
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compiled(x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            out = compiled(x)
        for _ in range(2):
            x.normal_(generator=gen)
            x.copy_(x.softmax(1))
            g.replay()
            with monkeypatch.context() as patch:
                patch.setattr(ref, "_deterministic_tie_break", priority)
                expected = torch.cat(
                    [
                        ref.balanced_dual_price(block, top_k=4, iterations=steps)
                        for block in x.chunk(4)
                    ]
                )
            assert torch.equal(out, expected)
            assert all(
                (part.flatten().bincount(minlength=e) == 256).all()
                for part in out.chunk(4)
            )
            assert (out.flatten().bincount(minlength=e) == 1024).all()
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "e,steps,offset", [(32, 3, 0.0), (32, 1, -2.0), (128, 1, -2.0)]
)
def test_route_compiled_backward(e, steps, offset):
    from rtx.experimental_parallel_qb import route
    from rtx.routing import BalancedRouter, RoutingKernelConfig

    router = BalancedRouter(
        64,
        e,
        affinity_precision="bf16_fp32" if offset else "fp32",
        top_k=4,
        config=RoutingKernelConfig(
            qb_backend="native_warp_fused",
            metadata_backend="cute",
            packed_row_backend="warp",
            quota_cache_items=4,
            quota_threads=256,
            quota_early_exit=True,
            packed_repair_backend="split_warp",
        ),
        device="cuda",
        autotune="off",
    )
    # The standard zero projection makes the input derivative identically zero.
    torch.nn.init.normal_(router.projection_weight, std=0.02)
    x = torch.randn(
        e * 256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    with pytest.raises(ValueError):
        route(router, x[:4096])

    with pytest.raises(ValueError):
        route(router, x, price_steps=0)
    with pytest.raises(ValueError):
        route(router, x, bias_offset=-1)

    @torch.compile(fullgraph=True, dynamic=False)
    def forward(x):
        return route(router, x, price_steps=steps, bias_offset=offset)

    result = forward(x)
    ids = result.inverse // 1024
    assert (ids.sort(1).values.diff(dim=1) > 0).all()
    assert all(
        (part.flatten().bincount(minlength=e) == 256).all() for part in ids.chunk(4)
    )
    weights = result.route_weights.flatten()[result.inverse]
    torch.testing.assert_close(weights.sum(1), torch.ones(e * 256, device=x.device))
    grad, ds, db = torch.autograd.grad(
        weights[:, 0].sum(), (x, router.logit_scale, router.score_bias)
    )
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    from rtx._routing_sequence import reference_transport

    if offset:
        from benchmarks.train_router_condition import affinity

        loga = affinity("offset")(router, x)
    else:
        loga = router.log_affinities(x)
    logp = reference_transport(loga, 512, 4, 5)
    expected = logp.gather(1, ids.long()).softmax(1)
    torch.testing.assert_close(weights, expected, atol=1e-5, rtol=1e-5)
    dx, scale_grad, bias_grad = torch.autograd.grad(
        expected[:, 0].sum(), (x, router.logit_scale, router.score_bias)
    )
    torch.testing.assert_close(ds, scale_grad, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(db, bias_grad, atol=2e-3, rtol=2e-4)
    assert (grad.float() - dx.float()).norm() < 0.02 * dx.float().norm()


def test_flat_edu_repair_graph(monkeypatch):
    n, e = 51200, 100
    gen = torch.Generator(device="cuda").manual_seed(221)
    x = torch.rand((n, e), device="cuda", generator=gen)
    args = (4, 5, 64, True, 1024, "native_warp_fused", 256, 4, 256, True)
    with monkeypatch.context() as patch:
        patch.setattr(hard, "_early_max_threads", lambda *_: 0)
        baseline = hard.HardRoutingPlan(x, *args)
    candidate = hard.HardRoutingPlan(x, *args)
    for scores in (x, x.round(), torch.zeros_like(x), x.softmax(1)):
        expected = baseline(scores)
        actual = candidate(scores)
        assert torch.equal(actual, expected)
        assert torch.equal(candidate.phase, baseline.phase)
        assert torch.equal(candidate.loads, baseline.loads)
        assert torch.equal(candidate.loads, actual.flatten().bincount(minlength=e))
        assert (actual.sort(1).values.diff(dim=1) > 0).all()
        if candidate.phase.item() < 64:
            assert (candidate.loads == 2048).all()

    # Exercise both sides of the stage boundary even for easy inputs.
    for plan in (baseline, candidate):
        plan.scores.copy_(x)
        plan.initialize()
        plan.phase.fill_(15)
        plan.body(plan.early_op)
        plan.body()
    for name in ("current", "loads", "phase"):
        assert torch.equal(getattr(candidate, name), getattr(baseline, name))
    assert candidate.phase.item() == 17


@pytest.mark.parametrize("steps", [3, 1])
def test_edu_selector_does_not_enable_four_pool_policy(steps):
    from rtx.experimental_parallel_qb import _assign

    x = torch.empty((25600, 100), device="cuda")
    with pytest.raises(ValueError, match="Expected E128"):
        _assign(x, 733, steps)
