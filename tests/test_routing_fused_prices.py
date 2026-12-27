"""Check both stages of the flat fused pricing kernel on changing inputs."""

import pytest
import torch

from rtx import _routing_hard as hard

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@gpu
@pytest.mark.parametrize(
    "n,e,k,threads",
    [
        (4096, 32, 2, 64),
        (15360, 60, 6, 128),
        (4098, 36, 6, 256),
        (8192, 64, 8, 128),
        (16384, 96, 6, 256),
        (32768, 128, 4, 256),
        (32769, 36, 12, 128),
        (38400, 100, 4, 256),
        (51200, 100, 4, 256),
        (51225, 100, 4, 256),
        (61440, 120, 4, 256),
        (65535, 60, 4, 256),
        (65536, 128, 4, 256),
    ],
)
def test_price_columns(n, e, k, threads):
    torch.manual_seed(872)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((n, e), device="cuda")
        p = torch.randn((e,), device="cuda")
        scratch = torch.empty((e, n), device="cuda")
        out = torch.empty_like(p)
        hard.fused_prices_into(x, p, scratch, out, k, threads)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            hard.fused_prices_into(x, p, scratch, out, k, threads)
        for mode in ("normal", "ties", "zero", "special", "near"):
            x.normal_()
            p.normal_()
            if mode == "ties":
                x.round_()
                p.round_()
            if mode == "zero":
                x.zero_()
                x[1::2, ::2] = -0.0
                p.zero_()
            if mode == "special":
                x[::16, 0] = torch.inf
                x[::16, 1] = -torch.inf
                x[::32, 2] = torch.nan
            if mode == "near":
                p.fill_(0.5)
                x.mul_(1e-7).add_(0.5)
            graph.replay()
            cutoff = hard.warp_quantile(x - p, k, 128)
            expected = x - cutoff[:, None]
            torch.testing.assert_close(
                scratch.T, expected, rtol=0, atol=0, equal_nan=True
            )
            prices = hard.quantile(expected, n * k // e, 128, True)
            assert torch.equal(prices.view(torch.int32), out.view(torch.int32))
            torch.testing.assert_close(
                out,
                expected.sort(dim=0, descending=True).values[n * k // e],
                rtol=0,
                atol=0,
                equal_nan=True,
            )


def test_tokens_autotuning_and_precompilation():
    from rtx.autotune._compile_jobs import hard_routing
    from rtx.autotune.routing import flat_geometry_opening, make_routing_adapter
    from rtx.autotune.varlen_routing import make_adapter
    from rtx.routing import RoutingKernelConfig

    backend = "native_warp_fused"
    c = RoutingKernelConfig(qb_backend=backend, qb_threads=256)
    assert c.to_token()[8] == 5
    assert RoutingKernelConfig(qb_backend="native_warp_wide").to_token()[8] == 4
    assert RoutingKernelConfig.from_token(c.to_token()) == c
    for n, e, k, allowed in [
        (1024, 64, 4, False),
        (4096, 32, 32, False),
        (4096, 32, 2, True),
        (8192, 16, 4, False),
        (15360, 60, 6, True),
        (32768, 128, 4, True),
        (36864, 128, 4, True),
        (51200, 100, 4, True),
        (65568, 128, 4, False),
        (65536, 128, 4, True),
    ]:
        adapter = make_routing_adapter(
            n, e, k, None, initial=c, device={"multiprocessor_count": 170}
        )
        assert (backend in adapter.axes["qb_backend"]) == allowed
        assert (adapter.initial_config.qb_backend == backend) == allowed
        jobs = list(hard_routing({"m": n, "n": e, "k": k, "repair_rounds": 64}, c))
        assert any(j.symbol == "compile_fused_prices" for j in jobs) == allowed
        if allowed:
            assert any(
                p.config.qb_backend == backend for p in flat_geometry_opening(adapter)
            )
            assert not any("quantile" in j.symbol for j in jobs)
            assert any(j.symbol == "compile_select" for j in jobs)
    packed = make_adapter(8192, 2, 64, 4, 5, c, None)
    assert backend not in packed.axes["qb_backend"]
    assert packed.initial_config.qb_backend == "native_warp"


@gpu
def test_fused_schema_and_errors():
    x = torch.randn((4096, 32), device="cuda")
    p = torch.zeros(32, device="cuda")
    scratch = torch.empty((32, 4096), device="cuda")
    out = torch.empty_like(p)
    checks = torch.library.opcheck(
        hard.fused_prices_into,
        (x, p, scratch, out, 4, 256),
        test_utils=("test_schema", "test_faketensor"),
    )
    assert set(checks.values()) == {"SUCCESS"}
    for bad, k, t in [
        (x, 4, 256),
        (scratch, 32, 256),
        (scratch, 4, 32),
        (scratch.half(), 4, 256),
    ]:
        with pytest.raises(ValueError, match="fused QB"):
            hard.fused_prices_into(x, p, bad, out, k, t)


@gpu
@pytest.mark.parametrize(
    "n,e,k", [(1024, 64, 4), (4096, 32, 2), (8192, 64, 8), (32768, 128, 4), (51200, 100, 4)]
)
def test_router_equivalence(n, e, k):
    from rtx.routing import BalancedRouter, RoutingKernelConfig

    torch.manual_seed(135)

    def make(name):
        return BalancedRouter(
            32,
            e,
            top_k=k,
            router_dim=16,
            device="cuda",
            config=RoutingKernelConfig(qb_backend=name, qb_threads=256),
        )

    base = make("native_warp_wide")
    fused = make("native_warp_fused")
    with torch.no_grad():
        base.projection_weight.normal_(std=0.05)
    fused.load_state_dict(base.state_dict())
    for _ in range(2):
        x = torch.randn(n, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        expected = base(x)
        actual = fused(x)
        for key in ("expert_ids", "inverse", "route_weights"):
            assert torch.equal(getattr(actual, key), getattr(expected, key))
        g = torch.randn_like(actual.route_weights)
        a = torch.autograd.grad(actual.route_weights, (x, *fused.parameters()), g)
        b = torch.autograd.grad(expected.route_weights, (x, *base.parameters()), g)
        for lft, rgt in zip(a, b, strict=True):
            assert torch.isfinite(lft).all() and torch.equal(lft, rgt)


def test_progressive_opening_reaches_fused_candidate(tmp_path):
    from test_flat_router_opening import _engine

    for n, e, k in [(51200, 100, 4), (32768, 128, 4), (15360, 60, 6), (4096, 32, 2)]:
        engine, read = _engine(tmp_path / str(n), n=n, e=e, k=k, regions=True)
        engine.tune()
        rows = read()
        assert len(rows) == 8
        assert any(
            row["config"]["qb_backend"] == "native_warp_fused"
            and row["config"]["qb_threads"] == 256
            and row["metadata"].get("contrast") == "fused_columns"
            for row in rows
        )


@gpu
def test_independent_pools_use_existing_warp_schedule():
    from rtx.routing import BalancedRouter, RoutingKernelConfig

    torch.manual_seed(884)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(
            4096, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        cu = torch.tensor([0, 512, 2048, 4096], device="cuda", dtype=torch.int32)
        router = BalancedRouter(
            32,
            64,
            top_k=4,
            router_dim=16,
            device="cuda",
            config=RoutingKernelConfig(qb_backend="native_warp_fused"),
        )
        with torch.no_grad():
            router.projection_weight.normal_(std=0.05)
        actual = router(x, cu_seqlens=cu)
        router.config = RoutingKernelConfig(qb_backend="native_warp")
        router._refresh_selection_spec()
        expected = router(x, cu_seqlens=cu)
        for key in ("expert_ids", "inverse", "route_weights"):
            assert torch.equal(getattr(actual, key), getattr(expected, key))
        dy = torch.randn_like(expected.route_weights)
        a = torch.autograd.grad(actual.route_weights, x, dy)[0]
        b = torch.autograd.grad(expected.route_weights, x, dy)[0]
        assert torch.equal(a, b)
