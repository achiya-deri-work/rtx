"""Ragged soft solves on real rows, with one exact hard quota per expert."""

import math

import pytest
import torch

from benchmarks.audit_pooled_routing import retention
from rtx import BalancedMoE, BalancedRouter
from rtx._routing_pooled import segmented_transport
from rtx.routing import RoutingKernelConfig, SinkhornKernelConfig
from rtx.routing_workspace import serial_routing_workspace

SCOPE = "sequence_sinkhorn_pooled"
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")


def offsets(lengths, device="cpu"):
    return torch.tensor([0, *lengths], device=device).cumsum(0, dtype=torch.int32)


def oracle(x, lengths, k, steps):
    parts = []
    for z in x.split(lengths):
        if len(z):
            for _ in range(steps):
                z = z.log_softmax(1) + math.log(k)
                z = z.log_softmax(0) + math.log(len(z) * k / x.size(1))
            parts.append(z)
    return torch.cat(parts)


def check_route(route, n, e, k):
    ids, weights, inverse = route
    c = math.ceil(n / (e // math.gcd(e, k))) * k // math.gcd(e, k)
    assert ids.shape == weights.shape == (e, c)
    assert inverse.shape == (n, k)
    assert inverse.unique().numel() == n * k
    assert ((inverse // c).sort(dim=1).values.diff(dim=1) > 0).all()
    torch.testing.assert_close(
        ids.flatten()[inverse], torch.arange(n, device=ids.device)[:, None].expand(n, k)
    )
    torch.testing.assert_close(
        weights.flatten()[inverse].sum(1), torch.ones(n, device=ids.device)
    )
    unused = torch.ones(e * c, device=ids.device, dtype=torch.bool)
    unused[inverse] = False
    assert not weights.flatten()[unused].count_nonzero()


def test_mass_and_uniform():
    mass = torch.tensor([[0.310, 0.290, 0.285, 0.115]])
    a = torch.tensor([[0, 2]])
    r = retention(mass, a, [0, 1])
    assert r["mass"] == pytest.approx(0.595 / 0.6)
    assert r["overlap"] == 0.5
    assert retention(torch.ones_like(mass), a, [1])["excess"] is None


def test_scope_contract():
    router = BalancedRouter(
        16, 8, top_k=2, backend="torch", padding="error", routing_scope=SCOPE
    )
    x = torch.randn(12, 16, dtype=torch.bfloat16)
    # Fractional per-sequence mass is valid when the joint quota is integral.
    check_route(router(x, cu_seqlens=offsets([3, 0, 9])), 12, 8, 2)
    with pytest.raises(ValueError, match="divisible"):
        router(x[:-1], cu_seqlens=offsets([3, 8]))
    with pytest.raises(ValueError, match="cu_seqlens"):
        router(x)
    with pytest.raises(ValueError, match="cu_seqlens"):
        router(x, cu_seqlens=offsets([4, -1, 9]))
    with pytest.raises(ValueError, match="routing_scope"):
        BalancedRouter(16, 8, routing_scope="unknown")
    with pytest.raises(ValueError, match="Conflicting"):
        BalancedMoE(
            16,
            8,
            16,
            top_k=2,
            shared_hidden_features=16,
            routing_scope=SCOPE,
            router_options={"routing_scope": "independent"},
        )


def test_moe_dense_and_ragged_cpu():
    torch.manual_seed(89)
    m = BalancedMoE(
        16,
        8,
        16,
        top_k=2,
        shared_hidden_features=16,
        backend="torch",
        routing_scope=SCOPE,
        autotune="off",
    )
    with torch.no_grad():
        m.router.projection_weight.normal_()
    x = torch.randn(15, 16, dtype=torch.bfloat16, requires_grad=True)
    cu = offsets([0, 3, 1, 11])
    logp = m.router.transport(x, cu_seqlens=cu)
    torch.testing.assert_close(
        logp, oracle(m.router.log_affinities(x).double(), [0, 3, 1, 11], 2, 5).float()
    )
    check_route(m.router(x, cu_seqlens=cu), 15, 8, 2)
    dy = torch.randn_like(x)

    def step(y):
        return y, *torch.autograd.grad(y, (x, *m.parameters()), dy)

    assert all(g.isfinite().all() for g in step(m(x, cu_seqlens=cu)))
    y = step(m(x.view(3, 5, 16)).flatten(0, 1))
    z = step(m(x, cu_seqlens=offsets([5] * 3)))
    for a, b in zip(y, z, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize(
    "lengths,e,k,steps",
    [
        ([0, 1, 0, 31, 32, 33, 0], 7, 3, 1),
        ([0, 127, 128, 129, 511, 512, 513, 0], 32, 4, 5),
        ([1281, 0, 63, 704] * 25, 100, 4, 5),
        ([1, 8192, 3, 0], 128, 6, 7),
    ],
)
def test_segmented_fp64_and_storage(lengths, e, k, steps):
    torch.manual_seed(985)
    cu = offsets(lengths, "cuda")
    config = RoutingKernelConfig(backward=SinkhornKernelConfig(256, 1, 8))
    x = torch.randn(sum(lengths), e, device="cuda", requires_grad=True)
    for scale in [0, 1, 12]:
        with torch.no_grad():
            x.normal_(std=scale)
        y, p = segmented_transport(x, cu, k, steps, config)
        assert not p.requires_grad
        saved = y.grad_fn.saved_tensors
        assert saved[2].numel() == 2 * steps * (len(x) + len(lengths) * e)
        assert saved[3].data_ptr() == x.data_ptr()
        ref = x.detach().double().requires_grad_()
        z = oracle(ref, lengths, k, steps)
        g = torch.randn(e, len(x), device="cuda").T
        dx = torch.autograd.grad(y, x, g)[0]
        dz = torch.autograd.grad(z, ref, g.double())[0]
        torch.testing.assert_close(y, z.float(), atol=2e-5, rtol=3e-6)
        torch.testing.assert_close(p, y.exp(), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(dx, dz.float(), atol=3e-5, rtol=1e-5)


@cuda
def test_compiled_ragged_two_forwards():
    torch.manual_seed(91)
    r = BalancedRouter(
        64, 32, top_k=4, routing_scope=SCOPE, autotune="off", device="cuda"
    )
    with torch.no_grad():
        r.projection_weight.normal_(std=0.1)
    x = torch.randn(2049, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = offsets([0, 512, 513, 1024], "cuda")
    g = torch.randn(32, 257, device="cuda")
    compiled = torch.compile(
        r, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), serial_routing_workspace():

        def run():
            a = compiled(x, cu_seqlens=cu)
            b = compiled(-x, cu_seqlens=cu)
            return (
                *a,
                *b,
                *torch.autograd.grad(
                    (a.route_weights, b.route_weights), (x, *r.parameters()), (g, -g)
                ),
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            vals = run()
        for lengths in [[1, 1, 0, 2047], [0, 513, 700, 836]]:
            cu.copy_(offsets(lengths, "cuda"))
            graph.replay()
            check_route(vals[:3], len(x), 32, 4)
            check_route(vals[3:6], len(x), 32, 4)
            for a, b in zip(vals, run(), strict=True):
                torch.testing.assert_close(a, b)
        stream.synchronize()


@cuda
def test_owned_mxfp8_tail_matches_explicit_panel():
    from rtx.moe import DEFAULT_MOE_CONFIG
    from rtx.optim import AdamW

    torch.manual_seed(803)
    model = BalancedMoE(
        512,
        32,
        128,
        top_k=4,
        shared_hidden_features=256,
        device="cuda",
        backend="mxfp8",
        config=DEFAULT_MOE_CONFIG,
        routing_scope=SCOPE,
        autotune="off",
    )
    opt = AdamW(model, lr=1e-4, autotune="off")
    pair = model._rtx_routed
    x = torch.randn(2049, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(x)
    with torch.no_grad():
        ids, w, inv = model.router(
            x, cu_seqlens=offsets([513, 0, 31, 512, 993], "cuda")
        )
    w.requires_grad_()

    def run(route):
        out = pair.routed(x, route)
        return out, *torch.autograd.grad(out, (x, w, *pair.edges), g)

    assert w.shape == (32, 257)
    pad = 384 - w.size(1)
    padded = (
        torch.nn.functional.pad(ids, (0, pad)),
        torch.nn.functional.pad(w, (0, pad)),
        inv + (inv // w.size(1)) * pad,
    )
    for actual, expected in zip(run((ids, w, inv)), run(padded), strict=True):
        torch.testing.assert_close(actual, expected)
    assert opt is not None
