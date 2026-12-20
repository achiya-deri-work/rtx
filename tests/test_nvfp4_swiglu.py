"""Grouped H256 row-scale epilogue, pack layout and saved-state contract."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")


def test_opt_in_only():
    from benchmarks.train_sparse_mlm import Encoder, configure_swiglu_pack

    with torch.device("meta"):
        for activation, precision in (
            ("situ", "nvfp4"),
            ("silu", "mxfp8"),
            ("silu", "bf16"),
        ):
            model = Encoder(activation, precision)
            assert model.blocks[0].swiglu_pack == "separate"
            with pytest.raises(ValueError, match="H256"):
                configure_swiglu_pack(model, "power2")


@cuda
@pytest.mark.parametrize("mode", ["power2", "exact"])
def test_swiglu_pack_and_projection(mode):
    from rtx._grouped_lowp import _expert_mm
    from rtx._nvfp4_moe import _pack_swiglu, _swiglu_down
    from rtx.fp4 import _outer_tensor_scale
    from rtx.kernels.nvfp4_quant import compile_nvfp4_quant
    from rtx.kernels.nvfp4_swiglu import PackSwiGLU

    torch.manual_seed(189)
    e, m, d = 3, 256, 384
    pre = torch.randn(e, m, 512, device="cuda", dtype=torch.bfloat16)
    pre[0].zero_()
    # Independently chosen per-expert maxima make a global or missing
    # expert offset detectable. All rows in an expert share its maximum.
    pre[1:].clamp_(min=-3, max=3)
    pre[1, :, 256] = 0.875
    pre[1:, :, 0] = 16
    pre[2, :, 256] = 48
    w = torch.randn(e, d, 256, device="cuda", dtype=torch.bfloat16)
    ws = _outer_tensor_scale(w, "power2")
    product, ax, sx, factors = _pack_swiglu(pre, ws, mode)
    g, u = pre.float().chunk(2, -1)
    expected = (F.silu(g) * u).bfloat16()
    torch.testing.assert_close(product, expected, rtol=0, atol=0)
    p, y = _swiglu_down(pre, w, ws, mode)
    assert torch.equal(p, product)
    quant = compile_nvfp4_quant(m, 256, PackSwiGLU(mode).config)
    for i in range(e):
        peak = product[i].abs().amax().float().reshape(1)
        rs = _outer_tensor_scale(product[i], mode)
        if mode == "exact" and i:
            rs = peak * (1 / 2688)
        assert torch.equal(factors.view(e, m)[i], (rs * ws).expand(m))
        q = torch.empty_like(ax[:m])
        s = torch.empty_like(sx[: m // 128])
        quant(product[i], q, s, rs)
        assert torch.equal(q, ax.view(e, m, -1)[i])
        assert torch.equal(
            s.view(torch.uint8), sx.view(e, m // 128, 2, 1024)[i].view(torch.uint8)
        )
        ref = _expert_mm(product[i : i + 1], w[i : i + 1], torch.cat((rs, ws)))
        assert torch.equal(y[i], ref[0])


@cuda
def test_fused_rows_changed_inputs_and_vjp():
    from rtx._grouped_lowp import _expert_mm
    from rtx._nvfp4_moe import prepared
    from tests.test_mxfp8_moe import make_route

    # Independent power-of-two normalization lets the original tensor-scale
    # kernel emulate each row without using the new packed layout or epilogue.
    def reference(pre, down, weight_scale, mode):
        g, u = pre.float().chunk(2, -1)
        p = (F.silu(g) * u).bfloat16()
        a = p.abs().amax(-1, keepdim=True).float()
        rs = torch.where(a > 0, torch.exp2(torch.ceil(torch.log2(a / 2688))), 1)
        y = _expert_mm(
            (p / rs).bfloat16(),
            down,
            torch.cat((torch.ones_like(weight_scale), weight_scale)),
        )
        return p, (y.float() * rs).bfloat16()

    torch.manual_seed(19)
    route = make_route(257, 8, 3, "cuda")
    route.route_weights.requires_grad_()
    x, gu, down = [
        (
            torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * scale
        ).requires_grad_()
        for shape, scale in [
            ((257, 128), 1),
            ((8, 512, 128), 0.05),
            ((8, 128, 256), 0.05),
        ]
    ]
    leaves = x, gu, down, route.route_weights
    dy = torch.randn_like(x, dtype=torch.float32)

    def run():
        y = prepared(x, gu, down, route, swiglu_pack="power2")
        return (y, *torch.autograd.grad(y, leaves, dy))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = run()
        for factor in (1, 8, 0):
            with torch.no_grad():
                x.mul_(factor)
            graph.replay()
            with patch("rtx._nvfp4_moe._swiglu_down", reference):
                expected = run()
            torch.testing.assert_close(outputs, expected, rtol=0, atol=0)

    torch.cuda.current_stream().wait_stream(stream)
