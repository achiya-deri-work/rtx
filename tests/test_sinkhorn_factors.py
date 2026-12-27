"""Check compact FP32 history against the per-entry forward Jacobians."""

import pytest
import torch

from rtx._routing_sequence import _cacheable, _layout, _Transport
from rtx.routing import RoutingKernelConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
TOKEN = tuple(
    RoutingKernelConfig(
        qb_backend="native_warp_fused",
        qb_threads=256,
        metadata_backend="cute",
        quota_cache_items=4,
        quota_threads=256,
        quota_early_exit=True,
        packed_row_backend="warp",
    ).to_token()
)


def transport(x, length, steps, compact):
    return _Transport.apply(x, length, 4, steps, TOKEN, compact)


@cuda
@pytest.mark.parametrize(
    "n,e,length,steps",
    [
        (51200, 100, 512, 5),
        (8192, 32, 512, 5),
        (15360, 60, 512, 5),
        (1024, 128, 256, 1),
        (2048, 64, 128, 7),
    ],
)
def test_exact(n, e, length, steps):
    torch.manual_seed(319)
    assert _cacheable(_layout(n, length, e, 4, steps, TOKEN), length)
    x = torch.randn(n, e, device="cuda", requires_grad=True)
    dy = torch.randn(e, n, device="cuda").T
    for scale in [1.0, 30.0, 0.0]:
        with torch.no_grad():
            x.normal_(std=scale)
            x[0].zero_()
            x[1, 1] = -1000

        def get(compact):
            y, p = transport(x, length, steps, compact)
            expected = 2 * steps * (n + n // length * e if compact else n * e)
            assert y.grad_fn.saved_tensors[0].numel() == expected
            assert not p.requires_grad
            return y, p, torch.autograd.grad(y, x, dy)[0]

        for a, b in zip(get(False), get(True), strict=True):
            assert b.isfinite().all()
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@cuda
def test_factor_reference_and_generic_fallback():
    from rtx._routing_sequence import reference_transport

    torch.manual_seed(137)
    for experts in (60, 61):
        x = torch.randn(2048, experts, device="cuda", requires_grad=True)
        grad = torch.randn_like(x)
        assert _cacheable(_layout(len(x), 512, experts, 4, 5, TOKEN), 512) == (experts == 60)
        y, p = transport(x, 512, 5, True)
        ref = x.detach().double().requires_grad_()
        z = reference_transport(ref, 512, 4, 5)
        torch.testing.assert_close(y, z.float(), atol=6e-6, rtol=2e-6)
        torch.testing.assert_close(p, y.exp())
        (dx,) = torch.autograd.grad(y, x, grad)
        (expected,) = torch.autograd.grad(z, ref, grad.double())
        torch.testing.assert_close(dx, expected.float(), rtol=1e-5, atol=1e-5)


@cuda
def test_fullgraph_replay_routes_and_derivatives():
    from rtx._routing_sequence import pooled_route
    from rtx.routing import BalancedRouter

    torch.manual_seed(987)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        router = BalancedRouter(
            64,
            100,
            top_k=4,
            config=RoutingKernelConfig.from_token(TOKEN),
            autotune="off",
            device="cuda",
            dtype=torch.float32,
        )
        x = torch.randn(12800, 64, device="cuda", requires_grad=True)
        dy = torch.randn(100, 512, device="cuda")
        params = (x, *router.parameters())

        def make(mode):
            def call(x):
                return pooled_route(router, x, 512, sinkhorn_history=mode)

            compiled = torch.compile(
                call, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )

            def dispatch():
                ids, w, inv = compiled(x)
                return ids, w, inv, *torch.autograd.grad(w, params, dy)

            dispatch()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                values = dispatch()
            return graph, values

        a, xs = make("full")
        b, ys = make("factors")
        with torch.no_grad():
            for _ in range(4):
                x.normal_()
                dy.normal_()
                a.replay()
                b.replay()
                for left, right in zip(xs, ys, strict=True):
                    assert right.isfinite().all()
                    torch.testing.assert_close(left, right, atol=0, rtol=0)
        stream.synchronize()
