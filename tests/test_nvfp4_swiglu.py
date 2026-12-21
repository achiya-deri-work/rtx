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
            for policy in ("power2", "recompute"):
                with pytest.raises(ValueError, match="H256"):
                    configure_swiglu_pack(model, policy)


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


@cuda
@pytest.mark.parametrize("variant", ["ordinary", "dot", "fast"])
@pytest.mark.parametrize("policy,reference", [("power2_mxfp8", "power2"), ("recompute", "separate")])
def test_product_training(variant, policy, reference):
    """Padded experts, changed inputs and all four adjoints on graph replay."""
    from rtx._nvfp4_moe import prepared
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(921)
    route = make_route(257, 8, 3, "cuda")
    x, gu, down = [
        (
            torch.randn(shape, device="cuda", dtype=torch.bfloat16) * scale
        ).requires_grad_()
        for shape, scale in [
            ((257, 128), 1),
            ((8, 512, 128), 0.05),
            ((8, 128, 256), 0.05),
        ]
    ]
    leaves = x, gu, down, route.route_weights.requires_grad_()
    dy = torch.randn_like(x, dtype=torch.float32)

    def step(policy):
        y = prepared(
            x,
            gu,
            down,
            route,
            swiglu_pack=policy,
            route_dot=variant == "dot",
            fast_backward=variant == "fast",
        )
        return y, *torch.autograd.grad(y, leaves, dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if policy == "recompute":
            def retained(mode):
                y = prepared(x, gu, down, route, swiglu_pack=mode)
                return sum(t.nbytes for t in y.grad_fn.saved_tensors if t is not None)

            assert retained(reference) - retained(policy) == 8 * 128 * 256 * 2
        for _ in range(2):
            step(policy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = step(policy)
        for factor in (1, 0.75, 0):
            with torch.no_grad():
                x.mul_(factor)
                dy.neg_()
            graph.replay()
            torch.testing.assert_close(outputs, step(reference), rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)


@cuda
def test_recompute_derivative_bytes():
    from rtx.kernels.mxfp8_moe_saved import compile_derivative

    @torch.compile(fullgraph=True)
    def product(gu):
        gate, up = gu.float().chunk(2, -1)
        return (F.silu(gate) * up).bfloat16()

    torch.manual_seed(842)
    m, h = 128, 256
    gu = torch.randn(m, 2 * h, device="cuda", dtype=torch.bfloat16)
    dh = torch.randn_like(gu[:, :h]).contiguous()
    # Include values close to rounding boundaries for SiLU division.
    for i, gate in enumerate((0.0004444122314453125, 0.78515625, -15, -22)):
        rows = gu[i * 32:i * 32 + 16]
        rows[:, :h] = gate
        rows[:, h:] = (torch.arange(h, device="cuda") + 126 * 128).short().view(torch.bfloat16)

    def buffers(rows, cols):
        return [torch.empty(rows, cols // k, dtype=torch.uint8, device="cuda") for k in (1, 32)]

    def run(recompute):
        p = gu if recompute else product(gu)
        out = [*buffers(m, 2 * h), *buffers(2 * h, m), *buffers(h, m)]
        op = compile_derivative(1, m, h, False, True, recompute_product=recompute)
        op(dh, gu, gu, p, p, *out)
        return out

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("slots", [128, 384, 512])
def test_dual_product_bytes(slots):
    from rtx._nvfp4_moe import _pack_swiglu

    torch.manual_seed(841)
    pre = torch.randn(3, slots, 512, device="cuda", dtype=torch.bfloat16)
    pre[0].zero_()
    pre[1, ::32, 256:] *= 256
    ws = torch.tensor([0.125], device="cuda")
    p, x, sx, factors = _pack_swiglu(pre, ws, "power2")
    (pt, spt), a, sa, f = _pack_swiglu(pre, ws, "power2", dual=True)
    assert torch.equal(a, x)
    assert torch.equal(sa.view(torch.uint8), sx.view(torch.uint8))
    assert torch.equal(f, factors)

    blocks = p.mT.float().reshape(3, 256, slots // 32, 32)
    peak = blocks.abs().amax(-1)
    exponent = torch.ceil(torch.log2(peak / 448)).clamp(-127, 127)
    assert torch.equal(spt, (exponent + 127).byte())
    expected = (blocks / torch.exp2(exponent[..., None].double())).float().to(pt.dtype)
    assert torch.equal(pt.view(torch.uint8), expected.reshape_as(pt).view(torch.uint8))
