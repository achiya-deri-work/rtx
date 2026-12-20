"""Constrained routing invariants and experimental grouped expert contracts."""

import pytest
import torch

import rtx
from rtx._grouped_lowp import _mm
from rtx.constrained import constrained_capacity

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)


def check(route, lo, hi):
    ids, w, inv, mask = route
    n = mask.shape[0]
    e, c = ids.shape
    assert (ids.sort(1).values.diff(dim=1) > 0).all()
    assert ((mask.sum(1) >= lo) & (mask.sum(1) <= hi)).all()
    assert (inv[~mask] == -1).all()
    assert torch.equal(inv[mask].sort().values, torch.arange(e * c, device=ids.device))
    assert torch.equal(ids.flatten()[inv[mask]], torch.where(mask)[0])
    torch.testing.assert_close(
        (w.flatten()[inv] * mask).sum(1), torch.ones(n, device=ids.device)
    )


@pytest.mark.parametrize("precision", ["fp32", "bf16_projection", "bf16", "bf16_fp32"])
@pytest.mark.parametrize(
    "shape",
    [(1, 4, 1, 4, 4), (127, 8, 1, 4, 2.5), (512, 36, 3, 16, 6), (32, 4, 2, 2, 2)],
)
def test_bounds_and_gradients(precision, shape):
    torch.manual_seed(54)
    n, e, lo, hi, avg = shape
    layer = rtx.ConstrainedRouter(
        32,
        e,
        min_routes=lo,
        max_routes=hi,
        mean_routes=avg,
        affinity_precision=precision,
    )
    x = torch.randn(n, 32, dtype=torch.bfloat16, requires_grad=True)
    check(layer(x), lo, hi)
    torch.nn.init.normal_(layer.projection_weight, std=0.02)
    route = layer(x)
    check(route, lo, hi)
    assert route.expert_ids.shape == (e, round(n * avg / e))
    assert route.route_weights.dtype == torch.float32
    route.route_weights.square().sum().backward()
    assert all(t.grad.isfinite().all() for t in (x, *layer.parameters()))


def test_rejections():
    with pytest.raises(ValueError, match="Exact"):
        constrained_capacity(7, 8, 1, 3, 2, mean_policy="exact")
    with pytest.raises(ValueError, match="No equal"):
        constrained_capacity(1, 8, 1, 3, 2)
    with pytest.raises(ValueError, match="precision"):
        rtx.BalancedRouter(32, 8, affinity_precision="fp16")
    with pytest.raises(ValueError, match="128"):
        rtx.BalancedMoE(
            128, 8, 64, shared_hidden_features=128, top_k=2, backend="nvfp4"
        )


def test_torch_layer():
    model = rtx.ConstrainedMoE(
        32,
        8,
        16,
        min_routes=2,
        max_routes=6,
        mean_routes=3,
        shared_hidden_features=16,
        num_shared_experts=2,
        backend="torch",
    )
    x = torch.randn(48, 32, dtype=torch.bfloat16, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape
    y.float().sum().backward()
    assert all(t.grad.isfinite().all() for t in (x, *model.parameters()))
    with pytest.raises(ValueError, match="single"):
        model(x.unsqueeze(0))


@cuda
@pytest.mark.parametrize("k", [128, 256])
def test_grouped(k):
    torch.manual_seed(23)
    a, b = [
        torch.randn(3, r, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for r in (128, 256)
    ]
    y = _mm(a, b, True)
    g = torch.randn_like(y)
    da, db = torch.autograd.grad(y, (a, b), g)
    for z, left, right, f, tol in [
        (y, a, b, True, 0.16),
        (da, g, b.mT, False, 0.05),
        (db, g.mT, a.mT, False, 0.05),
    ]:
        ref = left @ right.mT
        separate = torch.cat(
            [
                _mm(i.contiguous(), j.contiguous(), f)
                for i, j in zip(left.split(1), right.split(1))
            ]
        )
        assert torch.equal(z, separate)
        assert (z - ref).float().norm() < tol * ref.float().norm()


@cuda
@pytest.mark.parametrize("which", ["balanced", "constrained"])
def test_compiled(which):
    torch.manual_seed(54)
    args = {
        "shared_hidden_features": 128,
        "num_shared_experts": 0,
        "backend": "nvfp4",
        "device": "cuda",
    }
    if which == "balanced":
        args["nvfp4_gate_scale"] = "four_over_six"
        layer = rtx.BalancedMoE(
            128,
            8,
            128,
            top_k=3,
            router_options={"affinity_precision": "bf16"},
            autotune="off",
            **args,
        )
    else:
        layer = rtx.ConstrainedMoE(
            128,
            8,
            128,
            min_routes=1,
            max_routes=6,
            mean_routes=3,
            repair_rounds=8,
            affinity_precision="bf16_projection",
            **args,
        )
    assert layer.save_expert_output and layer.backward_state == "nvfp4_saved_bf16"
    torch.nn.init.normal_(layer.router.projection_weight, std=0.02)
    x = torch.randn(257, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.compile(layer, fullgraph=True, dynamic=False)(x)
    assert y.isfinite().all()
    grads = torch.autograd.grad(y, (x, *layer.parameters()), torch.randn_like(x))
    assert all(t.isfinite().all() for t in grads)
    if which == "constrained":
        check(layer.router(x), 1, 6)


@pytest.mark.parametrize("phase", ["forward", "train"])
def test_medium_pool_opening(phase):
    from rtx.autotune.routing import flat_geometry_opening, make_routing_adapter

    for k, e in [(6, 36), (4, 24), (36, 36)]:
        adapter = make_routing_adapter(
            3072, e, k, None, phase=phase, device={"multiprocessor_count": 170}
        )
        opening = flat_geometry_opening(adapter)
        combined = [
            p.config
            for p in opening
            if p.metadata["contrast"] == "warp_cached_metadata"
        ]
        if k > 32:
            assert not combined
            continue
        (cfg,) = combined
        assert cfg.qb_backend == "native_warp" and cfg.metadata_backend == "cute"
        assert cfg.flat_column_shards_forward == 8 and cfg.quota_early_exit
        assert cfg.flat_column_shards_backward == (8 if phase == "train" else 0)
        assert adapter.rejection(cfg) is None


@cuda
def test_projection_fp32_result_compiled():
    torch.manual_seed(824)
    router = rtx.BalancedRouter(
        768, 36, top_k=6, device="cuda", autotune="off", affinity_precision="bf16_fp32"
    )
    torch.nn.init.normal_(router.projection_weight, std=0.02)
    x = torch.randn(3072, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    eager = router.log_affinities(x)
    y = torch.compile(router.log_affinities, fullgraph=True, dynamic=False)(x)
    assert y.dtype == torch.float32
    torch.testing.assert_close(eager, y, rtol=1e-4, atol=1e-5)
    g = torch.randn_like(y)
    leaves = (x, *router.parameters())
    for t, u in zip(
        torch.autograd.grad(y, leaves, g),
        torch.autograd.grad(eager, leaves, g),
        strict=True,
    ):
        assert (t - u).float().norm() < 0.02 * u.float().norm() + 1.0e-6


@cuda
def test_real_pool():
    torch.manual_seed(42)
    router = rtx.ConstrainedRouter(
        768, 36, min_routes=3, max_routes=16, mean_routes=6, device="cuda"
    )
    x = torch.randn(3072, 768, device="cuda", dtype=torch.bfloat16)
    for randomized in (False, True):
        if randomized:
            torch.nn.init.normal_(router.projection_weight, std=0.02)
        route = router(x)
        assert route.expert_ids.shape == (36, 512)
        check(route, 3, 16)


@cuda
def test_nvfp4_packed_isolation():
    torch.manual_seed(11)
    model = rtx.BalancedMoE(
        128,
        8,
        128,
        top_k=3,
        backend="nvfp4",
        autotune="off",
        shared_hidden_features=128,
        num_shared_experts=0,
        device="cuda",
        router_options={"affinity_precision": "bf16_fp32"},
    )
    torch.nn.init.normal_(model.router.projection_weight, std=0.02)
    x = torch.randn(257, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor([0, 125, 257], device="cuda", dtype=torch.int32)
    out = model(x, cu_seqlens=offsets)
    (dx,) = torch.autograd.grad(out[:125].float().square().sum(), x)
    assert dx[:125].norm() > 0 and torch.count_nonzero(dx[125:]) == 0
    assert torch.isfinite(out).all()


@cuda
def test_constrained_mxfp8_replay():
    layer = rtx.ConstrainedMoE(
        128,
        8,
        128,
        shared_hidden_features=128,
        num_shared_experts=0,
        min_routes=1,
        max_routes=6,
        mean_routes=3,
        repair_rounds=8,
        device="cuda",
    )
    torch.nn.init.normal_(layer.router.projection_weight, std=0.02)
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            layer(x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = layer(x)
        before = out.clone()
        x.normal_()
        g.replay()
        assert torch.equal(out, layer(x)) and not torch.equal(out, before)
    s.synchronize()


def test_quick_opening_measures_combination():
    from rtx.autotune.outcomes import TrialOutcome
    from rtx.autotune.routing import make_flat_effort_autotuner, make_routing_adapter
    from rtx.autotune.store import InMemoryTuningStore

    attempts = []

    def evaluate(c):
        attempts.append(c)
        return TrialOutcome("ok", median_ms=1.0)

    adapter = make_routing_adapter(
        3072, 36, 6, evaluate, device={"multiprocessor_count": 170}
    )
    tuner = make_flat_effort_autotuner(
        adapter,
        InMemoryTuningStore(),
        rtx.AutotunePolicy.preset("quick", confirmation_repeats=0),
    )
    tuner.tune()
    assert any(
        c.qb_backend == "native_warp"
        and c.metadata_backend == "cute"
        and c.quota_early_exit
        and c.flat_column_shards_forward == 8
        and c.flat_column_shards_backward == 8
        for c in attempts
    )


def test_scale_and_repair_options_reject_typos():
    with pytest.raises(ValueError, match="repair_execution"):
        rtx.ConstrainedRouter(128, 8, repair_execution="once")
    for backend, scale in [("mxfp8", "four_over_six"), ("nvfp4", "auto")]:
        with pytest.raises(ValueError, match="nvfp4_gate_scale"):
            rtx.BalancedMoE(
                128,
                8,
                128,
                shared_hidden_features=128,
                top_k=2,
                backend=backend,
                nvfp4_gate_scale=scale,
            )


@cuda
def test_adaptive_crosses_phase_boundary_on_replay():
    from rtx._constrained_plan import adaptive
    from rtx.constrained import _schedule

    n, e, c = 3072, 36, 512
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # A feasible schedule needs no swaps. Ties exercise late repair.
        token = torch.arange(n, device="cuda")[:, None]
        expert = torch.arange(e, device="cuda")[None, :]
        initial = ((token // c) == (expert % 6)).float()
        x = initial.clone()
        args = (c, 3, 16, 64)
        assert adaptive(x, *args)[2].item() == 0
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            ids, loads, phase = adaptive(x, *args)
        for scores in (torch.zeros_like(x), initial):
            x.copy_(scores)
            g.replay()
            assert torch.equal(ids, _schedule(x, *args))
            assert (loads.min() >= 3) and (loads.max() <= 16)
            assert phase.item() == 0 if scores is initial else phase.item() > 4
    stream.synchronize()


@cuda
def test_adaptive_differentiable_weights():
    torch.manual_seed(431)
    router = rtx.ConstrainedRouter(
        128,
        8,
        min_routes=1,
        max_routes=6,
        mean_routes=3,
        repair_rounds=16,
        device="cuda",
    )
    torch.nn.init.normal_(router.projection_weight, std=0.02)
    x = torch.randn(257, 128, dtype=torch.bfloat16, requires_grad=True, device="cuda")

    def run(execution):
        router.repair_execution = execution
        route = router(x)
        grads = torch.autograd.grad(
            route.route_weights.square().sum(), (x, *router.parameters())
        )
        return route, grads

    torch.testing.assert_close(run("adaptive"), run("fixed"))


@cuda
@pytest.mark.parametrize("variable", [False, True])
def test_prepared_nvfp4_against_explicit_gather(variable):
    from rtx._grouped_lowp import routed
    from rtx._nvfp4_moe import prepared

    torch.manual_seed(244)
    if variable:
        router = rtx.ConstrainedRouter(
            128, 8, min_routes=1, max_routes=6, mean_routes=3, device="cuda"
        )
    else:
        router = rtx.BalancedRouter(128, 8, top_k=3, device="cuda", autotune="off")
    torch.nn.init.normal_(router.projection_weight, std=0.02)
    x = torch.randn(257, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    gu, down = [
        torch.empty(8, m, 128, dtype=x.dtype, device=x.device)
        .normal_(std=0.02)
        .requires_grad_()
        for m in (256, 128)
    ]
    route = router(x.detach())
    leaves = (x, gu, down, route.route_weights)
    dy = torch.randn_like(x, dtype=torch.float32)
    ref = routed(x, gu, down, route, "nvfp4")
    y = prepared(x, gu, down, route)
    torch.testing.assert_close(y, ref)
    grads = torch.autograd.grad(y, leaves, dy)
    oracle = torch.autograd.grad(ref, leaves, dy)
    # The reference gather backward adds in BF16. Prepared sums dX in FP32.
    for a, b, limit in zip(grads, oracle, (0.008, 0.005, 0.005, 1e-5), strict=True):
        assert (a.float() - b.float()).norm() < limit * b.float().norm()


@cuda
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_nvfp4_glu_adjoint(activation):
    from rtx.routing import BalancedRouting

    torch.manual_seed(412)

    def rand(*shape, scale):
        return (
            torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * scale
        ).requires_grad_()

    n, e, d, h = 512, 4, 128, 128
    x = rand(n, d, scale=2)
    gu = rand(e, 2 * h, d, scale=0.45)
    down = rand(e, d, h, scale=0.03)
    ids = torch.randperm(n, device="cuda").reshape(e, -1)
    inv = ids.flatten().argsort().view(n, 1)
    w = torch.rand(ids.shape, device="cuda", requires_grad=True)
    route = BalancedRouting(ids, w, inv)
    g, u = _mm(x[ids], gu, True).float().chunk(2, -1)
    if activation == "situ":
        product = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    else:
        product = torch.nn.functional.silu(g) * u
    ref = (_mm(product.bfloat16(), down, True).float() * w[..., None]).view(n, d)[
        inv.flatten()
    ]

    def call(x, gu, down, route):
        return rtx.nvfp4_routed_experts(x, gu, down, route, activation=activation)

    y = torch.compile(call, fullgraph=True, dynamic=False)(x, gu, down, route)
    leaves = (x, gu, down, w)
    dy = torch.randn_like(y)
    a = torch.autograd.grad(y, leaves, dy)
    b = torch.autograd.grad(ref, leaves, dy)
    for actual, expected in zip((y, *a), (ref, *b), strict=True):
        err = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert err < 0.01, err
