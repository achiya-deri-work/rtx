"""Saved-state parity for the experimental NVFP4 grouped gate epilogue."""

import pytest
import torch

from rtx._nvfp4_moe import _gate, _gate_glu, prepared


def test_dense_and_grouped_compiler_contracts():
    from rtx.configs.nvfp4 import NVFP4Problem
    from rtx.configs.pingpong import pingpong_config
    from rtx.kernels.nvfp4_gemm import compile_nvfp4_gemm, compile_nvfp4_grouped_gemm

    shape = NVFP4Problem(128, 256, 256)
    config = pingpong_config(fp4=True, tile_k=256)
    with pytest.raises(ValueError):
        compile_nvfp4_gemm(shape, config, outer_factor_mode="expert_row")
    with pytest.raises(ValueError, match="positive experts"):
        compile_nvfp4_grouped_gemm(shape, config, experts=0, outer_factor_mode="pair")
    with pytest.raises(ValueError, match="paired factors"):
        compile_nvfp4_grouped_gemm(
            shape, config, experts=2, outer_factor_mode="expert_row", gate_activation="silu"
        )


def test_epilogue_requires_hybrid_scale():
    with pytest.raises(ValueError, match="hybrid AMAX"):
        prepared(None, None, None, None, swiglu_pack="epilogue")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize(("act", "d", "h"), [("silu", 128, 128), ("situ", 256, 256)])
def test_epilogue_saved_state_and_padded_vjp(act, d, h):
    from rtx._nvfp4_moe import _gate_impl
    from rtx.fp4 import _outer_tensor_scale
    from rtx.kernels.nvfp4_quant import compile_nvfp4_quant
    from rtx.kernels.nvfp4_swiglu import PackSwiGLU
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(171)
    n, e = 257, 8
    route = make_route(n, e, 3, "cuda")
    route.route_weights.requires_grad_()
    x, g, dw = [
        (
            torch.randn(*size, device="cuda", dtype=torch.bfloat16) * scale
        ).requires_grad_()
        for size, scale in [((n, d), 1), ((e, 2 * h, d), 0.05), ((e, d, h), 0.05)]
    ]
    dy = torch.randn_like(x, dtype=torch.float32)
    outer = torch.cat([_outer_tensor_scale(t, "power2") for t in (x, g, dw)])
    leaves = x, g, dw, route.route_weights

    def run(mode):
        y = prepared(x, g, dw, route, outer=outer, activation=act, swiglu_pack=mode)
        return (y, *torch.autograd.grad(y, leaves, dy))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            run("epilogue")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run("epilogue")
        for factor in (1, -2, 0):
            with torch.no_grad():
                x.mul_(factor)
                outer[:1].copy_(_outer_tensor_scale(x, "power2"))
                inputs = (x, g, route.expert_ids, route.inverse, outer[:2])
                ref = _gate(*inputs, "amax")
                pre, product, maxima = _gate_glu(*inputs, act)
                assert torch.equal(pre, ref)
                gate, up = ref.float().chunk(2, -1)
                if act == "situ":
                    values = (4 * (gate / 4).tanh() * gate.sigmoid()) * (
                        25 * (up / 25).tanh()
                    )
                else:
                    values = torch.nn.functional.silu(gate) * up
                torch.testing.assert_close(
                    maxima.amax(), values.abs().amax(), rtol=5e-7, atol=0
                )
                torch.testing.assert_close(
                    product, values.bfloat16(), rtol=0.008, atol=0
                )
                # With a known outer factor every FP4 byte and scale must
                # match the ordinary standalone pack, including padded rows.
                scale = _outer_tensor_scale(maxima, "power2")
                saved, p, codes, scales = _gate_impl(
                    *inputs, "amax", None, None, None, None, act, scale
                )
                assert torch.equal(saved, pre)
                assert torch.equal(p, product)
                ref_codes, ref_scales = (
                    torch.empty_like(codes),
                    torch.empty_like(scales),
                )
                compile_nvfp4_quant(codes.size(0), h, PackSwiGLU.config)(
                    product.flatten(0, 1), ref_codes, ref_scales, scale
                )
                assert torch.equal(codes, ref_codes)
                assert torch.equal(
                    scales.view(torch.uint8), ref_scales.view(torch.uint8)
                )
            graph.replay()
            expected = run("separate")
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
