"""NVFP4 token-order saved inputs must round-trip every packed byte."""

import pytest
import torch

from rtx.experimental_situ_moe import _gradient_gather, _scatter, _scatter_saved


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width,k", [(256, 2), (512, 4), (1024, 4), (1280, 8)])
def test_scatter_saved(width, k):
    n = 256
    x = torch.randn(n, width, dtype=torch.bfloat16, device="cuda")
    r = torch.rand(n, device="cuda") + 0.5
    outer = torch.ones(1, device="cuda")
    inverse = torch.randperm(n * k, device="cuda").view(n, k)

    def run():
        q, s, eq, index, tq, ts = _scatter_saved(x, outer, r, inverse)
        return (q, s, eq, index, *_gradient_gather(tq, ts, index, True, True))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            got = run()
        for _ in range(3):
            x.normal_()
            x[0].zero_()
            x[1, 1] = 64
            inverse.copy_(torch.randperm(n * k, device="cuda").view(n, k))
            graph.replay()
            ref = _scatter(x, outer, r, inverse)
            for a, b in zip(got, (*ref, *ref[:2]), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hidden", [128, 256])
@pytest.mark.parametrize("padded", [False, True])
def test_same_expert_gradients(hidden, padded):
    from rtx.experimental_situ_moe import SiTUExpertSchedule, _routed
    from rtx.routing import BalancedRouting

    torch.manual_seed(148)
    n, d, e, k = 512, 512, 4, 2
    x = torch.randn(n, d, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    gu = (torch.randn(e, 2 * hidden, d, device="cuda") * 0.02).bfloat16().requires_grad_()
    w = (torch.randn(e, d, hidden, device="cuda") * 0.02).bfloat16().requires_grad_()
    ids = torch.stack([torch.randperm(n, device="cuda") for _ in range(k)])
    inverse = (ids.argsort(1) + torch.arange(k, device="cuda")[:, None] * n).T.contiguous()
    ids = ids.view(e, -1)
    weights = torch.rand(ids.shape, device="cuda", requires_grad=True)
    if padded:
        # 509 real rows, one dummy and a partially filled 128-row tail.
        from rtx.routing import BalancedRouter
        x = x[:509].detach().requires_grad_()
        router = BalancedRouter(d, e, top_k=k, backend="torch", autotune="off",
                                routing_scope="sequence_sinkhorn_pooled")
        cu = torch.tensor([0, 1, 1, 300, 509], dtype=torch.int32)
        with torch.no_grad():
            route = router(x.detach().cpu(), cu_seqlens=cu)
        ids, weights, inverse = (v.cuda() for v in route)
        weights.requires_grad_()
    route = BalancedRouting(ids, weights, inverse)
    grad = torch.randn_like(x)
    plan = SiTUExpertSchedule(
        adjoint="strips_wide",
        dx_panel=128,
        down_panel=128,
        weights_first=not padded,
        scatter_input=not padded,
        packed_gather=True,
        down_peaks=True,
    )

    def run(compact):
        torch.cuda.manual_seed(553)
        y = _routed(
            x,
            gu,
            w,
            route,
            schedule=plan,
            rotation_size=16,
            route_gradient="hidden",
            square_weights=hidden == 128,
            graph_cast=False,
            save_tokens=compact,
        )
        return (y, *torch.autograd.grad(y, (x, gu, w, weights), grad), torch.cuda.get_rng_state())

    baseline = run(False)
    for a, b in zip(baseline, run(True), strict=True):
        assert torch.isfinite(b).all()
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tile", ["32x16", "64x32x128", "64x64x256"])
@pytest.mark.parametrize("reverse", [False, True])
def test_indexed_partner(tile, reverse):
    from rtx.experimental_situ_moe import _reuse_pack

    n, d, h, e, k = 512, 1024, 256, 4, 4
    m = n * k

    def random(*shape):
        return torch.rand(*shape, device="cuda")

    inv = torch.randperm(m, device="cuda").view(n, k)
    fx = random(1)
    slot_q, slot_s, _, index, q, s = _scatter_saved(
        torch.randn(n, d, device="cuda", dtype=torch.bfloat16), fx, random(n) + 0.5, inv
    )
    dw = random(e * 2 * h, m // e // 16).bfloat16()
    dx = random(m, 2 * h // 16).bfloat16()
    spec = [fx, random(128), dw, random(1), random(*dw.shape)]
    grad = [dx, random(1), random(*dx.shape), random(1)]
    reference = _reuse_pack([slot_q, slot_s, *spec], grad, e, True, True, tile, reverse)
    indexed = _reuse_pack([q, s, *spec], grad, e, True, True, tile, reverse, index)
    for a, b in zip(reference, indexed, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_staged_batches():
    from benchmarks.train_packed_1b import capture_training

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):

        class Toy:
            weight = torch.tensor(1.0, device="cuda", requires_grad=True)

            def zero_grad(self, set_to_none):
                self.weight.grad = None

        opt = Toy()

        def fn(a, b, c):
            x = (a + b * 2 + c * 3).float()
            return x.sum() * opt.weight, x.mean()

        data = tuple(
            torch.randint(0, 300, (16, 512), dtype=d) for d in [torch.int16, torch.int32, torch.int16]
        )
        play = capture_training(opt, fn, data)
        actual = torch.stack([play(data, i) for i in range(16)])
        expected = (data[0] + 2 * data[1] + 3 * data[2]).float()
        assert torch.equal(actual.cpu(), torch.stack([expected.sum(1), expected.mean(1)], 1))
