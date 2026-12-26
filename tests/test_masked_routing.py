"""Fixed sample transport with one global integer assignment and metadata plan."""

import pytest
import torch

from rtx import _routing_reference as ref
from rtx._routing_sequence import _Transport, pooled_route, reference_transport
from rtx.routing import BalancedRouter, RoutingKernelConfig


def test_fractional_target_and_batch_quotas():
    torch.manual_seed(818)
    r = BalancedRouter(32, 6, top_k=2, backend="torch", dtype=torch.float32)
    torch.nn.init.normal_(r.projection_weight)
    x = torch.randn(48, 32, requires_grad=True)
    ids, w, inv = pooled_route(r, x, 16)
    logp = reference_transport(r.log_affinities(x), 16, 2, 5)
    hard = ref.balanced_dual_price(
        logp.detach().exp(), top_k=2, iterations=5, repair_rounds=64
    )
    expected = ref.routing_metadata(logp, hard, num_real_tokens=48)
    for lhs, rhs in zip((ids, w, inv), expected, strict=True):
        torch.testing.assert_close(lhs, rhs)
    assert ids.shape == (6, 16)
    torch.testing.assert_close(w.flatten()[inv].sum(1), torch.ones(48))
    (dx,) = torch.autograd.grad(w.flatten()[inv[:16, 0]].sum(), x)
    assert dx[:16].abs().max() > 0 and not dx[16:].count_nonzero()
    with pytest.raises(ValueError, match="complete"):
        pooled_route(r, x[:-1], 16)
    with pytest.raises(ValueError, match="integral"):
        pooled_route(r, x[:16], 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")
@pytest.mark.parametrize(
    "samples,experts,bf16",
    [
        (8, 32, False),
        (16, 32, False),
        (15, 60, False),
        (16, 128, False),
        (64, 128, False),
        (64, 128, True),
    ],
)
def test_pooled_cuda(samples, experts, bf16):
    large = samples == 64
    width = 768 if large else 512
    cfg = RoutingKernelConfig(
        qb_backend="native_warp_fused",
        **({"qb_threads": 256} if large else {}),
        metadata_backend="cute",
        packed_row_backend="warp",
        quota_threads=256,
        quota_cache_items=4,
        quota_early_exit=True,
        flat_row_backend="warp_cached",
        flat_column_shards_forward=8,
        flat_column_shards_backward=8,
    )
    torch.manual_seed(741)
    with torch.cuda.stream(torch.cuda.Stream()):
        r = BalancedRouter(
            width,
            experts,
            top_k=4,
            config=cfg,
            device="cuda",
            dtype=torch.bfloat16 if bf16 else torch.float32,
            affinity_precision="bf16_fp32" if bf16 else "fp32",
        )
        torch.nn.init.normal_(r.projection_weight)
        n = samples * 512
        capacity = n * 4 // experts
        x = torch.randn(n, width, device="cuda", requires_grad=True)
        s = r.log_affinities(x).detach().requires_grad_()

        def tr(t):
            return _Transport.apply(t, 512, 4, 5, tuple(cfg.to_token()))[0]

        lp = tr(s)
        oracle = reference_transport(s, 512, 4, 5)
        torch.testing.assert_close(lp, oracle, atol=5e-6, rtol=2e-6)
        torch.testing.assert_close(
            lp.exp().view(samples, 512, experts).sum(1),
            lp.new_full((samples, experts), 512 * 4 / experts),
        )
        grad = torch.randn_like(lp)
        grad[512:] = 0
        got = torch.autograd.grad(lp, s, grad)[0]
        expected = torch.autograd.grad(oracle, s, grad)[0]
        torch.testing.assert_close(got, expected, atol=4e-6, rtol=1e-5)
        assert got[512:].count_nonzero() == 0
        edited = s.detach().clone()
        edited[512:1024].normal_()
        assert torch.equal(tr(edited)[:512], lp[:512])

        def call(x):
            return pooled_route(r, x, 512)

        compiled = torch.compile(call, fullgraph=True, dynamic=False)
        ids, w, inv = compiled(x)
        assert ids.shape == (experts, capacity) and inv.shape == (n, 4)
        assert torch.equal(
            ids.flatten()[inv],
            torch.arange(n, device=x.device)[:, None].expand(-1, 4),
        )
        selected = inv // capacity
        assert selected.sort(1).values.diff(dim=1).min() > 0
        assert ((ids < 512).sum(1) * experts != 512 * 4).any()
        picked = w.flatten()[inv]
        torch.testing.assert_close(picked.sum(1), torch.ones_like(picked[:, 0]))
        soft = reference_transport(r.log_affinities(x), 512, 4, 5)
        expected = soft.gather(1, selected).softmax(-1)
        torch.testing.assert_close(picked, expected, atol=5e-6, rtol=2e-5)
        (dx,) = torch.autograd.grad(picked[:512, 0].sum(), x)
        assert dx[:512].abs().max() > 0 and not dx[512:].count_nonzero()
        (dx_ref,) = torch.autograd.grad(expected[:512, 0].sum(), x)
        if bf16:
            # _Projection.backward rounds its upstream and its product to BF16.
            # Beyond the FP32 bound, accept at most one adjacent output code.
            actual, ref_dx = dx[:512], dx_ref[:512]
            assert not dx_ref[512:].count_nonzero()
            assert (actual - ref_dx).norm() < 1e-4 * ref_dx.norm()
            close = torch.isclose(actual, ref_dx, atol=1e-5, rtol=1e-4)
            adjacent = torch.nextafter(ref_dx.bfloat16(), actual.bfloat16())
            assert torch.all(close | (actual == adjacent.float()))
        else:
            torch.testing.assert_close(dx, dx_ref, atol=1e-5, rtol=1e-4)
