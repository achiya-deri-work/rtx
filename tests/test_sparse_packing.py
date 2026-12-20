"""Sparse RMSNorm to token NVFP4 and the MXFP8 expert backward schedule."""

import pytest
import torch

from benchmarks.sparse_update import configure_study
from tests.test_sparse_outer import small

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")


@pytest.mark.parametrize("key", ["rms_pack", "fast_backward"])
def test_explicit_policy(key):
    with pytest.raises(ValueError, match="hybrid"):
        configure_study(small("cpu"), "compact", **{key: True})


def test_bf16_grad_requires_specialized_backward():
    with pytest.raises(ValueError, match="specialized backward"):
        configure_study(
            small("cpu"), "compact", outer_scales="hybrid", bf16_residual_grad=True
        )


@cuda
def test_rms_reference_and_replay():
    from rtx._nvfp4_moe import _rms_pack
    from rtx.configs.nvfp4 import NVFP4QuantConfig
    from rtx.kernels.nvfp4_quant import compile_nvfp4_quant

    torch.manual_seed(835)
    with torch.cuda.stream(torch.cuda.Stream()):
        n = 257
        x = torch.randn(n, 768, device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        w = torch.randn(768, device="cuda", dtype=torch.float32)
        outer = torch.tensor([1 / 32], device="cuda")
        upstream = torch.randn_like(x)
        x.requires_grad_()
        w.requires_grad_()
        cfg = NVFP4QuantConfig(values_per_lane=8, load_bits=128, packed_store_bits=32)
        quant = compile_nvfp4_quant(n, 768, cfg)

        def run():
            z, q, s, inv = _rms_pack(x, w, outer, 1e-5)
            dx, dw = torch.autograd.grad(z, (x, w), upstream)
            return z, q, s, inv, dx, dw

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            z, q, s, inv, dx, dw = run()
        for factor in [1 / 32, 1 / 16]:
            with torch.no_grad():
                outer.fill_(factor)
                x[1:].normal_()
                w.mul_(0.9)
            graph.replay()
            target, ref = torch.ops.aten._fused_rms_norm(x.float(), [768], w, 1e-5)
            torch.testing.assert_close(inv, ref, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(z, target.bfloat16(), rtol=0.008, atol=0)
            gx, gw = torch.ops.aten._fused_rms_norm_backward(
                upstream.float(), x.float(), [768], inv, w, [True, True]
            )
            torch.testing.assert_close(dx, gx.bfloat16(), rtol=0, atol=0)
            torch.testing.assert_close(dw, gw, rtol=1e-5, atol=1e-5)
            assert not (q.requires_grad or s.requires_grad or inv.requires_grad)
            q2, s2 = torch.empty_like(q), torch.empty_like(s)
            quant(z.detach(), q2, s2, outer)
            assert torch.equal(q, q2)
            assert torch.equal(s.view(torch.uint8), s2.view(torch.uint8))


@cuda
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_fast_backward_and_prepacked_gate(activation):
    from rtx._nvfp4_moe import _rms_pack, prepared
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(835)
    with torch.cuda.stream(torch.cuda.Stream()):
        route = make_route(257, 8, 3, "cuda")
        route.route_weights.requires_grad_()
        x = torch.randn(257, 768, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(768, device="cuda")
        factors = torch.tensor([1 / 32, 1 / 1024, 1 / 1024], device="cuda")
        z, q, s, _ = _rms_pack(x, w, factors[:1], 1e-5)
        z.requires_grad_()
        gu, down = [
            (
                torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
            ).requires_grad_()
            for shape in ((8, 512, 768), (8, 768, 256))
        ]
        dy = torch.randn_like(z, dtype=torch.float32)

        def run(fast, residual=False):
            y = prepared(
                z,
                gu,
                down,
                route,
                activation=activation,
                outer=factors,
                packed_input=(q, s) if fast else None,
                fast_backward=fast,
                bf16_residual=fast and residual,
            )
            if residual:
                y = y.bfloat16()
            return y, *torch.autograd.grad(
                y, (z, gu, down, route.route_weights), dy.to(y.dtype)
            )

        torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)
        torch.testing.assert_close(run(True, True), run(False, True), rtol=0, atol=0)
        with pytest.raises(ValueError, match="token"):
            prepared(z, gu, down, route, outer=factors, packed_input=(q[:-1], s))
