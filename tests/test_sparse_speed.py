"""Contract checks for exact routing variants and sparse trainer kernels."""

from dataclasses import replace

import pytest
import torch

from rtx.routing import RoutingKernelConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX CUDA required")


def test_cached_flat_choices_have_distinct_identities():
    from rtx.autotune.routing import flat_geometry_opening, make_routing_adapter

    adapter = make_routing_adapter(
        7680, 60, 4, None, device={"multiprocessor_count": 170}
    )
    cached = next(
        p.config
        for p in flat_geometry_opening(adapter)
        if p.metadata["contrast"] == "cached_columns_wide_radix"
    )
    assert RoutingKernelConfig.from_token(cached.to_token()) == cached
    assert RoutingKernelConfig.from_dict(cached.to_dict()) == cached
    assert adapter.rejection(cached) is None
    assert cached.flat_row_backend == "warp_cached"
    assert cached.qb_backend == "native_warp_wide"
    assert (
        len(
            {
                adapter.config_id(c)
                for c in (
                    cached,
                    replace(cached, flat_row_backend="warp"),
                    replace(cached, qb_backend="native_warp"),
                )
            }
        )
        == 3
    )


@cuda
@pytest.mark.parametrize(
    "n,e,k", [(7680, 60, 4), (3072, 36, 6), (1024, 16, 4), (1071, 17, 1)]
)
def test_cached_transport_matches_original(n, e, k):
    from rtx._routing_execution import sinkhorn

    x = torch.randn(n, e, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)

    def apply(backend):
        cfg = RoutingKernelConfig(
            flat_column_shards_forward=8,
            flat_column_shards_backward=8,
            flat_row_backend=backend,
        )
        y, h = sinkhorn(x, k, 5, tuple(cfg.to_token()))
        return (y, h, *torch.autograd.grad(y, x, dy))

    torch.testing.assert_close(apply("warp_cached"), apply("warp"), atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("n,rank", [(7680, 512), (1027, 1026), (8191, 0)])
def test_parallel_radix_matches_serial(n, rank):
    from rtx._routing_hard import quantile

    x = torch.randint(-3, 4, (n, 17), device="cuda").float()
    x[:4] = x.new_tensor([float("inf"), float("-inf"), -0.0, float("nan")])[:, None]
    assert torch.equal(
        quantile(x, rank, 1024, True).view(torch.int32),
        quantile(x, rank, 128, True).view(torch.int32),
    )


@cuda
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("precision", ["bf16", "mxfp8", "nvfp4"])
def test_expert_master_update_matches_reference(tmp_path, compact, precision):
    from benchmarks.sparse_update import CompactTrainer, FusedTrainer
    from benchmarks.sparse_update_check import main

    with torch.cuda.stream(torch.cuda.Stream()):
        result = main(
            tmp_path / "errors.json",
            CompactTrainer if compact else FusedTrainer,
            precision,
        )
    assert any(row[0] > 1 for row in result) and any(row[0] < 1 for row in result)
    assert max(abs(row[0] - row[1]) for row in result) < 1e-5
    assert max(max(row[2:]) for row in result) < 2e-5


@cuda
def test_peak_and_route_dot_on_padded_experts():
    from rtx._nvfp4_moe import prepared
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(59)
    route = make_route(257, 8, 3, "cuda")
    route.route_weights.requires_grad_()
    x, gu, down = [
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
        for shape in [(257, 128), (8, 256, 128), (8, 128, 128)]
    ]
    leaves = x, gu, down, route.route_weights
    dy = torch.randn_like(x, dtype=torch.float32)
    for activation in ("silu", "situ"):
        ref = prepared(x, gu, down, route, activation=activation)
        peaks = [p.detach().view(-1, 128).abs().amax(1) for p in (gu, down)]
        out = prepared(
            x, gu, down, route, activation=activation, peaks=peaks, route_dot=True
        )
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        a = torch.autograd.grad(out, leaves, dy)
        b = torch.autograd.grad(ref, leaves, dy)
        torch.testing.assert_close(a[:3], b[:3], atol=0, rtol=0)
        assert (a[3] - b[3]).norm() < 2e-6 * b[3].norm()
