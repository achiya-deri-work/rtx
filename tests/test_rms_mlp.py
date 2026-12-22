"""Pre-norm SwiGLU storage, quantizer parity and first-order gradients."""

import pytest
import torch

import rtx
from rtx._rms_mlp import _pack

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM12x CUDA",
)
MODES = ("standard", "dual", "checkpointed")


@pytest.fixture(autouse=True)
def isolate_norm_specializations():
    # Independent static workloads exhaust Dynamo's per-code specialization
    # limit when run together. Preserve reuse checks within each test.
    code = rtx.MXFP8MLP.forward.__code__
    torch._dynamo.reset_code(code)
    yield
    torch._dynamo.reset_code(code)


def test_explicit_options():
    layer = rtx.MXFP8MLP(256, 512, device="meta")
    x = torch.empty(128, 256, device="meta", dtype=torch.bfloat16)
    assert set(layer.state_dict()) == {"gate_up_weight", "down_weight"}
    with pytest.raises(ValueError, match="norm_weight"):
        layer(x, norm_policy="dual")
    with pytest.raises(ValueError, match="recompute"):
        rtx.mxfp8_mlp(
            x,
            layer.gate_up_weight,
            layer.down_weight,
            norm_weight=x[0],
            backward_state="mxfp8",
        )


@cuda
@pytest.mark.parametrize(
    "m,k,warps", [(17, 288, 1), (33, 768, 2), (129, 1536, 4), (19, 4096, 8)]
)
def test_exact_packing(m, k, warps):
    torch.manual_seed(764)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1].fill_(1.0e-7)
    x[2, 30] = 4000
    w = torch.randn(k, device=x.device)
    w[:32] = 0
    args = x, w, 1e-5, "dual", warps
    r, z, q, s = _pack(*args)
    torch.testing.assert_close(
        r, (x.float().square().mean(-1) + 1e-5).rsqrt(), rtol=5.0e-7, atol=0.0
    )
    expected = ((x.float() * r[:, None]) * w).bfloat16()
    assert torch.equal(z, expected)
    # Independent E8M0 exponent rounding and E4M3 conversion at the BF16 boundary.
    blocks = expected.float().view(m, -1, 32)
    a = blocks.abs().amax(-1)
    frac, exp = torch.frexp(a)
    codes = torch.where(a == 0, 0, (exp + 118 + (frac > 0.875)).clamp_min(0))
    payload = (blocks * (127 - codes.clamp_min(1)).float().exp2()[..., None]).to(
        torch.float8_e4m3fn
    )
    assert torch.equal(s, codes.byte())
    assert torch.equal(q, payload.view(torch.uint8).view_as(q))
    rc, none, qc, sc = _pack(x, w, 1e-5, "checkpointed", warps)
    assert (
        none.numel() == 0
        and torch.equal(rc, r)
        and torch.equal(qc, q)
        and torch.equal(sc, s)
    )
    if k == 768:
        torch.library.opcheck(_pack, args)


def inputs(m, k):
    torch.manual_seed(333)
    layer = rtx.MXFP8MLP(k, 2 * k, device="cuda")
    x = torch.randn(
        2, m // 2, k, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w = torch.randn(k, device="cuda", requires_grad=True)
    dy = torch.randn(*x.shape, 2, device=x.device, dtype=x.dtype)[..., 0]
    return layer, x, w, dy


@cuda
@pytest.mark.parametrize("m,k", [(256, 768), (2048, 1536)])
def test_compile_and_saved_state(m, k):
    from rtx._rms_mlp import _key
    from rtx.mlp import _parse

    layer, x, w, dy = inputs(m, k)
    cfg = _parse(_key(m, k, 2 * k, k, None))
    leaves = (x, w, *layer.parameters())

    def run(y):
        return (y, *torch.autograd.grad(y, leaves, dy))

    # Reference uses ordinary autograd with the producer's inverse RMS
    # and an independent differentiable reduction for its derivative.
    inv = _pack(x.detach().view(m, k), w.detach(), 1e-5, "standard", 4)[0].view(
        2, -1, 1
    )
    dense = x.float()
    rr = (dense.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
    z = (dense * (inv + (rr - rr.detach())) * w).bfloat16()
    ref = run(rtx.mxfp8_mlp(z, *layer.parameters(), config=cfg))
    compiled = torch.compile(layer, fullgraph=True, dynamic=False)
    for policy in MODES:

        def call(f, policy=policy):
            return f(x, norm_weight=w, norm_policy=policy)

        y = call(layer)
        saved = y.grad_fn.next_functions[0][0].saved_tensors
        assert saved[0].data_ptr() == x.data_ptr()
        assert saved[4].shape == (m,) and saved[4].dtype == torch.float32
        assert (saved[-1] is None) == (policy == "checkpointed")
        if saved[-1] is not None:
            assert torch.equal(saved[-1], z.view(m, k))
        for result in (run(y), run(call(compiled))):
            for i, (a, b) in enumerate(zip(result, ref, strict=True)):
                assert torch.isfinite(a).all()
                if i in (0, 3, 4):
                    assert torch.equal(a, b)
                else:
                    assert (a.float() - b.float()).norm() <= 0.0005 * b.float().norm()


@cuda
@pytest.mark.parametrize("only", range(4))
def test_partial(only):
    layer, x, w, dy = inputs(128, 256)
    leaves = (x, w, *layer.parameters())
    for i, t in enumerate(leaves):
        t.requires_grad_(i == only)

    def grad(mode):
        y = layer(x, norm_weight=w.bfloat16(), norm_policy=mode)
        return torch.autograd.grad(y, leaves[only], dy)[0]

    torch.testing.assert_close(grad("checkpointed"), grad("standard"), rtol=0, atol=0)


@cuda
def test_validation():
    layer, x, w, _ = inputs(128, 256)
    for kw in ({"norm_eps": 0.0}, {"norm_warps": 3}, {"norm_policy": "other"}):
        with pytest.raises(ValueError):
            layer(x, norm_weight=w, **kw)
    with pytest.raises(ValueError, match="norm_weight"):
        layer(x, norm_weight=w[:128])


@cuda
def test_replay():
    layer, x, w, dy = inputs(256, 768)

    def step():
        y = layer(x, norm_weight=w, norm_policy="checkpointed")
        return (y, *torch.autograd.grad(y, (x, w, *layer.parameters()), dy))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        for _ in range(2):
            x.detach().normal_()
            dy.normal_()
            graph.replay()
            for a, b in zip(actual, step(), strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    stream.synchronize()


@cuda
def test_overlapping_calls_and_explicit_config():
    from dataclasses import replace

    layer, x, w, dy = inputs(256, 768)
    layer.config = replace(layer.config, gate_backend="prequant")

    def call(inp):
        return layer(inp, norm_weight=w, norm_policy="checkpointed", norm_warps=2)

    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    other = torch.randn_like(x, requires_grad=True)

    def grads(y, inp):
        return torch.autograd.grad(y, (inp, w, *layer.parameters()), dy)

    compiled(x)
    y1, y2 = compiled(x), compiled(other)
    for y, inp in ((y2, other), (y1, x)):
        ref = call(inp)
        assert torch.equal(y, ref)
        for a, b in zip(grads(y, inp), grads(ref, inp), strict=True):
            assert (a.float() - b.float()).norm() <= 0.0005 * b.float().norm()


@cuda
def test_gate_input_operator():
    from rtx._mlp_forward import _allocate, _packed_input
    from rtx._rms_mlp import _key
    from rtx.mlp import _parse

    layer, x, w, _ = inputs(128, 256)
    x = x.detach().flatten(0, 1)
    gu, down = (p.detach() for p in layer.parameters())
    key = _key(128, 256, 512, 256, None)
    _, _, q, s = _pack(x, w.detach(), 1.0e-5, "checkpointed", 4)
    hidden, scales, gate, tail = _allocate(x, gu, down, _parse(key), packed=True)
    scratch = [torch.empty_like(x), hidden, scales, *gate, *tail]
    torch.library.opcheck(_packed_input, (q, s, gu, down, scratch, "silu", key))
    with pytest.raises(ValueError, match="scale codes"):
        _packed_input(q, s[:, :-1].contiguous(), gu, down, scratch, "silu", key)


@cuda
def test_unaligned_contiguous_views():
    torch.manual_seed(19)
    x = torch.randn(128 * 768 + 1, device="cuda", dtype=torch.bfloat16)[1:].view(
        128, 768
    )
    w = torch.randn(769, device="cuda")[1:]
    actual = _pack(x, w, 1e-5, "dual", 4)
    ref = _pack(x.clone(), w.clone(), 1e-5, "dual", 4)
    for a, b in zip(actual, ref, strict=True):
        assert torch.equal(a, b)


@cuda
def test_reconstructed_directional_packs():
    from rtx.kernels.mxfp8_quant import MXFP8QuantConfig, compile_mxfp8_transposed_quant
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.mxfp8_warp_reblock import WarpReblock

    m, k = 2048, 768
    _, x, w, _ = inputs(m, k)
    x, w = x.detach().view(m, k), w.detach()
    x[:32].zero_()
    x[:, 64:96].zero_()
    inv, z, q, s = _pack(x, w, 1e-5, "dual", 4)
    a, b = torch.empty_like(q), torch.empty_like(s)
    c, d = (
        x.new_empty((k, m), dtype=torch.uint8),
        x.new_empty((k, m // 32), dtype=torch.uint8),
    )
    launch(WarpReblock(False, 0, normalized=True), m, k, x, w, inv, a, b, c, d)
    tc, td = torch.empty_like(c), torch.empty_like(d)
    compile_mxfp8_transposed_quant(
        k, m, MXFP8QuantConfig(quant_math="fp32", quant_amax="fp32")
    )(z, tc.view(torch.float8_e4m3fn), td.view(torch.float8_e8m0fnu))
    for got, ref in zip((a, b, c, d), (q, s, tc, td), strict=True):
        assert torch.equal(got, ref)


@cuda
def test_fused_pingpong_auto():
    from rtx._mlp_schedules import training_default
    from rtx._rms_mlp import _PACK_WARPS
    from rtx.autotune.pingpong import mlp

    m, k = 2048, 768
    layer, x, w, dy = inputs(m, k)
    layer.config = mlp(training_default(m, k, 2 * k, k), gate=True)
    compiled = torch.compile(
        layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )

    def step(fused):
        y = compiled(
            x,
            norm_weight=w,
            norm_policy="checkpointed_fused" if fused else "checkpointed",
            norm_warps="auto" if fused else 4,
        )
        return y, *torch.autograd.grad(y, (x, w, *layer.parameters()), dy)

    for _ in range(2):
        x.detach().normal_()
        dy.normal_()
        torch.testing.assert_close(step(True), step(False), rtol=0, atol=0)
        for role in ("directional_backward", "checkpointed"):
            assert _PACK_WARPS[x.device.index, (m, k), role] in (1, 2, 4, 8)


@cuda
@pytest.mark.parametrize("policy", ["dual", "checkpointed_fused"])
def test_residual_norm_training(tmp_path, policy):
    base, x, w, dy = inputs(2048, 512)
    skip = torch.randn_like(x, requires_grad=True)
    layer = rtx.MXFP8MLP(512, 1024, device="cuda", autotune="balanced",
                         autotune_cache_dir=tmp_path,
                         tuning_policy=rtx.AutotunePolicy.preset("quick", max_trials=2))
    layer.load_state_dict(base.state_dict())
    args = dict(norm_weight=w, norm_policy=policy, residual=skip)
    layer.autotune_norm_(x, **args)
    layer.require_cached_().autotune_norm_(x, **args)
    with pytest.raises(RuntimeError, match="requires a cached winner"):
        layer.autotune_norm_(x, norm_eps=1e-4, **args)
    fn = torch.compile(layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    for _ in range(2):
        y, summed = fn(x, **args)
        s = x + skip
        ref = base(s, norm_weight=w, norm_policy=policy)
        assert torch.equal(s, summed)
        g = torch.autograd.grad(y + summed, (x, skip, w, *layer.parameters()), dy)
        r = torch.autograd.grad(ref + s, (x, skip, w, *base.parameters()), dy)
        for a, b in zip((y, *g), (ref, *r), strict=True):
            assert (a.float() - b.float()).norm() <= .005 * b.float().norm()
        x = torch.randn_like(x, requires_grad=True)


@cuda
def test_residual_pack_alignment_and_partial_gradient():
    from rtx._rms_mlp import _residual_pack

    m, k = 128, 256
    layer = rtx.MXFP8MLP(k, 2*k, device="cuda").requires_grad_(False)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    skip = torch.randn(m*k + 1, device="cuda", dtype=x.dtype)[1:].view_as(x).requires_grad_()
    w = torch.ones(k, device="cuda")
    args = (x, w, 1e-5, "dual", 4, skip.detach())
    *packed, summed = _residual_pack(*args)
    assert torch.equal(summed, x + skip)
    for a, b in zip(packed, _pack(summed, w, 1e-5, "dual", 4), strict=True):
        assert torch.equal(a, b)
    torch.library.opcheck(_residual_pack, args)
    y, s = layer(x, residual=skip, norm_weight=w, norm_policy="dual")
    ref = layer(x + skip, norm_weight=w, norm_policy="dual")
    dy = torch.randn_like(y)
    got = torch.autograd.grad(y + s, skip, dy)[0]
    expected = torch.autograd.grad(ref + (x + skip), skip, dy)[0]
    assert torch.equal(got, expected)
