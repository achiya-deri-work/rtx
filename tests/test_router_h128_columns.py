"""Keep E128 flat selection, autotune compilation and packed limits consistent."""

import pytest
import torch


@pytest.mark.parametrize("rows", [8192, 8193, 16384, 32768, 32769, 65535, 65536, 65537])
def test_select_columns(rows):
    from rtx.autotune._compile_jobs import hard_routing
    from rtx.routing import (
        RoutingKernelConfig,
        _byte_columns,
        _flat_byte_columns,
        _wide_columns,
    )

    assert not _byte_columns(rows, 128)
    assert _flat_byte_columns(rows, 128) == (8192 < rows <= 32768 or rows == 65536)
    assert _wide_columns(rows, 128) == (rows <= 32768 or rows == 65536)
    if rows > 8192:
        assert not _wide_columns(rows, 129)
    for name in ("native_warp", "native_warp_wide"):
        c = RoutingKernelConfig(qb_backend=name)
        jobs = hard_routing({"m": rows, "n": 128, "k": 4, "repair_rounds": 16}, c)
        quantiles = [j for j in jobs if j.symbol == "compile_quantile"]
        wide = name == "native_warp_wide" and (rows <= 32768 or rows == 65536)
        assert len(quantiles) == 1
        assert quantiles[0].args == (
            rows,
            128,
            rows // 32,
            1024 if wide else 128,
            True,
            wide,
            wide,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX CUDA required")
@pytest.mark.parametrize("rows", [8224, 16384, 32768, 65536])
def test_byte_selection(rows):
    from rtx import _routing_hard as hard

    torch.manual_seed(374)
    x = torch.randn(rows, 128, device="cuda")
    rank = rows // 32
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        hard.quantile(x, rank, 1024, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = hard.quantile(x, rank, 1024, True)
        for tied in (False, True):
            if tied:
                x.round_()
                x[:, 0] = 0
            graph.replay()
            expected = torch.topk(x, rank + 1, dim=0).values[-1]
            assert torch.equal(out, expected)
            narrow = hard._initialize_native(x, 4, 5, "native_warp", 128)
            wide = hard._initialize_native(x, 4, 5, "native_warp_wide", 128)
            assert all(torch.equal(a, b) for a, b in zip(narrow, wide, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX CUDA required")
@pytest.mark.parametrize("rows", [16384, 32768])
@pytest.mark.parametrize("experts", [64, 128])
def test_striped_transport(rows, experts):
    from rtx._routing_execution import sinkhorn
    from rtx.routing import RoutingKernelConfig

    torch.manual_seed(944)
    x = torch.randn(rows, experts, device="cuda", requires_grad=True)
    g = torch.randn_like(x)
    k = 4 if experts == 128 else 8

    def run(backend):
        c = RoutingKernelConfig(
            flat_row_backend=backend,
            flat_column_shards_forward=8,
            flat_column_shards_backward=8,
        )
        out, _ = sinkhorn(x, k, 5, tuple(c.to_token()))
        (grad,) = torch.autograd.grad(out, x, g)
        return out.detach(), grad

    for scale in (1, 5):
        with torch.no_grad():
            x.mul_(scale)
        expected = run("warp")
        actual = run("warp_cached")
        assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))


@pytest.mark.parametrize("rows,experts", [(16384, 64), (32768, 128), (65536, 128)])
def test_tuner_striped_identity(rows, experts):
    from dataclasses import replace

    from rtx.autotune.routing import make_routing_adapter
    from rtx.routing import RoutingKernelConfig

    c = RoutingKernelConfig(
        flat_row_backend="warp_cached",
        qb_backend="native_warp_wide",
        flat_column_shards_forward=8,
        flat_column_shards_backward=8,
    )
    a = make_routing_adapter(rows, experts, 4, None, initial=c)
    assert a.initial_config.flat_row_backend == "warp_cached"
    assert a.initial_config.qb_backend == "native_warp_wide"
    assert a.deserialize(a.serialize(c)) == a.initial_config
    assert a.config_id(c) != a.config_id(replace(c, flat_row_backend="warp"))
    assert a.config_id(c) != a.config_id(replace(c, qb_backend="native_warp"))
    for phase in ("forward", "backward"):
        assert (
            a.features(c)[f"derived.{phase}_column_apply_ctas"]
            == rows * experts // 1024
        )
    other = make_routing_adapter(rows, 96, 6, None, initial=c)
    assert other.initial_config.flat_row_backend == "warp"
    assert other.initial_config.qb_backend == "native_warp"
