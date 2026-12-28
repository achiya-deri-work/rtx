import pytest
import torch

from rtx.optim._prenorm import RMSNormLinear, _norm_vjp, _pack, rmsnorm_linear


def _sm120():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


gpu = pytest.mark.skipif(not _sm120(), reason="requires SM120")
EPS = 1e-5


def test_gain_is_fp32_when_projection_is_cast():
    projection = torch.nn.Linear(128, 128, bias=False)
    model = RMSNormLinear(projection)
    with torch.no_grad():
        model.weight[1] = 0.1234567
    before = model.weight.detach().clone()
    model.bfloat16()
    assert projection.weight.dtype == torch.bfloat16
    assert model.weight.dtype == torch.float32
    torch.testing.assert_close(model.weight, before, rtol=0, atol=0)


def _mx_decode(q, scales):
    return q.float() * scales.float().repeat_interleave(32, dim=1)


def _mx_ref(values):
    rows, width = values.shape
    padded = (width + 31) // 32 * 32
    groups = torch.nn.functional.pad(values, (0, padded - width)).view(rows, -1, 32)
    amax = groups.abs().amax(dim=-1, keepdim=True)
    scales = torch.exp2(torch.ceil(torch.log2(amax / 448)))
    safe = torch.where(scales > 0, scales, 1)
    quantized = (groups / safe).to(torch.float8_e4m3fn).float()
    return (quantized * scales).view(rows, padded)


def _fp4_levels(like):
    return like.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _nv_decode(q, scales):
    rows, bytes_ = q.shape
    levels = _fp4_levels(q)
    code = torch.stack((q & 15, q >> 4), dim=-1).view(rows, bytes_ * 2).long()
    values = levels[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    scales = (
        scales.float()
        .view(rows // 128, bytes_ // 64, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(rows, bytes_ // 8)
    )
    return values * scales.repeat_interleave(16, dim=1) / 128.0


def _nv_ref(values):
    groups = values.reshape(values.size(0), -1, 16)
    peak = groups.abs().amax(dim=-1, keepdim=True) * 128
    levels = _fp4_levels(values)
    midpoint = (levels[:-1] + levels[1:]) * 0.5
    # Ties select the even code.
    odd_left = torch.arange(7, device=values.device) % 2 == 1

    def candidate(divisor):
        scale = (peak / divisor).clamp(0.015625, 448).to(torch.float8_e4m3fn).float() / 128
        scaled = (groups / scale).abs()[..., None]
        idx = ((scaled > midpoint) | ((scaled == midpoint) & odd_left)).sum(dim=-1)
        quantized = torch.copysign(levels[idx], groups) * scale
        return quantized, (groups - quantized).square().sum(dim=-1, keepdim=True)

    six, err6 = candidate(6)
    four, err4 = candidate(4)
    return torch.where(err4 < err6, four, six).view_as(values)


@gpu
@pytest.mark.parametrize("nv,m,k", [(False, 131, 384), (True, 128, 384)])
def test_pack_matches_independent_fp32_norm_and_both_quantization_axes(nv, m, k):
    torch.manual_seed(84)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    gain = torch.randn(k, device="cuda")
    x[0].zero_()
    gain[::7] = 0
    q, s, qt, st, f, inv = _pack(x, gain, EPS, nv, True, "off", "", 0, 0.0, "reuse")
    norm = torch.nn.functional.rms_norm(x.float(), (k,), gain, EPS)
    torch.testing.assert_close(inv, torch.rsqrt(x.float().square().mean(dim=-1) + EPS))
    if nv:
        torch.testing.assert_close(f, f.new_tensor([1 / 128, 1 / 1024]), rtol=0, atol=0)
    decode = _nv_decode if nv else _mx_decode
    reference = _nv_ref if nv else _mx_ref
    for actual, values in ((decode(q, s), norm), (decode(qt, st), norm.T)):
        expected = reference(values)
        assert actual.shape == expected.shape
        # Independently reduced FP32 RMS and fit losses can resolve rare rounding ties differently.
        assert (actual != expected).float().mean().item() < 0.001
        torch.testing.assert_close(actual, expected, rtol=0.20, atol=0.01)
        rounded_before_pack = reference(values.bfloat16().float())
        assert (actual != rounded_before_pack).float().mean().item() > 0.01


@gpu
@pytest.mark.parametrize("need_x,need_gain", [(True, True), (False, True), (True, False)])
def test_norm_adjoint_at_zero_gains_and_zero_rows(need_x, need_gain):
    torch.manual_seed(41)
    m, k = 317, 384
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    dz = torch.randn_like(x)
    gain = torch.randn(k, device="cuda")
    gain[::4] = 0
    x[0] = 0
    inv = torch.rsqrt(x.float().square().mean(dim=-1) + EPS)
    dx, dg = _norm_vjp(x, gain, inv, dz, need_x, need_gain)
    x32 = x.float().requires_grad_()
    gain.requires_grad_()
    exact = torch.nn.functional.rms_norm(x32, (k,), gain, EPS)
    expected_x, expected_g = torch.autograd.grad(exact, (x32, gain), dz.float())
    if need_x:
        assert dx.dtype == torch.bfloat16
        torch.testing.assert_close(dx, expected_x.bfloat16(), atol=0.001, rtol=0.008)
    else:
        assert dx.numel() == 0
    if need_gain:
        assert dg.dtype == torch.float32
        torch.testing.assert_close(dg, expected_g, atol=3e-5, rtol=3e-5)
        assert dg[::4].abs().min() > 0
    else:
        assert dg.numel() == 0


@gpu
@pytest.mark.parametrize("storage,m", [("mxfp8", 131), ("nvfp4", 128)])
def test_optimizer_bound_projection_compile_capture_and_update(storage, m):
    import rtx
    from rtx.optim import AdamW

    torch.manual_seed(22)
    kwargs = {"device": "cuda", "dtype": torch.bfloat16}
    projection = rtx.MXFP8Linear(256, 384, autotune="off", **kwargs)
    model = RMSNormLinear(projection, autotune="off")
    opt = AdamW(model, weight_storage=storage, autotune="off", lr=0.01)
    x = torch.randn(m, 256, requires_grad=True, **kwargs)
    dy = torch.randn(m, 384, **kwargs)
    edge = projection.weight
    fun = torch.compile(model, fullgraph=True)

    saved = []

    def track(tensor):
        saved.append((tensor.data_ptr(), tensor.dtype, tensor.numel()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(track, lambda value: value):
        y = model(x)
    assert [(ptr, count) for ptr, dtype, count in saved if dtype == torch.bfloat16] == [
        (x.data_ptr(), x.numel())
    ]
    assert (model.weight.data_ptr(), torch.float32, 256) in saved
    assert sum(dtype == torch.float32 and count == m for _, dtype, count in saved) == 1
    eager = torch.autograd.grad(y, (x, model.weight, edge), dy)
    compiled = fun(x)
    compiled_grad = torch.autograd.grad(compiled, (x, model.weight, edge), dy)
    torch.testing.assert_close(y, compiled, rtol=0, atol=0)
    for eager_grad, grad in zip(eager, compiled_grad, strict=True):
        assert grad.isfinite().all()
        if storage == "mxfp8":
            torch.testing.assert_close(eager_grad, grad, rtol=0, atol=0)
        else:
            # NVFP4 backward samples independent scale-rounding noise.
            torch.testing.assert_close(
                eager_grad.float().norm(), grad.float().norm(), rtol=0.025, atol=0
            )
    assert compiled_grad[1].dtype == torch.float32
    del y, compiled

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(2):
            torch.autograd.grad(fun(x), (x, model.weight, edge), dy)
    torch.cuda.current_stream().wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=warm):
        captured = fun(x)
        captured_grad = torch.autograd.grad(captured, (x, model.weight, edge), dy)
    graph.replay()
    before = captured.clone()
    for grad in captured_grad:
        assert grad.isfinite().all()
    with torch.no_grad():
        x.mul_(0.8).add_(0.3)
    graph.replay()
    torch.testing.assert_close(captured, model(x), rtol=0, atol=0)
    assert not torch.equal(captured, before)
    for param, grad in zip((model.weight, edge), captured_grad[1:], strict=True):
        param.grad = grad.clone()
    opt.step()
    assert not torch.equal(captured, model(x))


@gpu
@pytest.mark.parametrize("kind", ["mxfp8", "direct"])
def test_qkv_stack_keeps_separate_gradient_edges(kind):
    from rtx.optim._linear import Stack

    torch.manual_seed(7)
    kwargs = {"device": "cuda", "dtype": torch.bfloat16}
    weights = tuple(torch.randn(n, 256, requires_grad=True, **kwargs) for n in (256, 128, 128))
    stack = Stack(weights, ("off", None, None), kind)
    stack.data = stack.pack(*(w.detach() for w in weights))
    x = torch.randn(128, 256, requires_grad=True, **kwargs)
    gain = torch.randn(256, device="cuda", requires_grad=True)
    joined = rmsnorm_linear(x, stack, gain)
    tail = rmsnorm_linear(x, stack, gain, start=1, count=2)
    torch.testing.assert_close(joined[:, 256:], tail, rtol=0, atol=0)
    grads = torch.autograd.grad(joined, (x, gain, *weights), torch.randn_like(joined))
    assert tuple(t.shape for t in grads) == (x.shape, gain.shape, *(w.shape for w in weights))
    assert all(t.isfinite().all() and t.count_nonzero() for t in grads)


@gpu
@pytest.mark.parametrize("tokens", [127,129,2049])
def test_nvfp4_attention_tail(tokens):
    import rtx
    import rtx.optim

    torch.manual_seed(902)
    a = rtx.MXFP8Attention(512,8,device="cuda")
    owner = rtx.optim.Muon(a, weight_storage="nvfp4", qkv_mode="head", lr=3e-4, autotune="off")
    x = torch.randn(tokens,512,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    w = torch.randn(512,device="cuda",requires_grad=True)
    stack = a.q_proj.product.stack
    assert stack.kind == a.out_proj.product.kind == "direct"
    for mode in ("qkv","o","norm"):
        dy = torch.randn(tokens,512 if mode=="o" else 1536,device="cuda",dtype=x.dtype)
        def run(value, mode=mode, dy=dy):
            torch.cuda.manual_seed(76)
            if mode=="o":
                y = a.out_proj(value)
                params = (a.out_proj.weight,)
            else:
                y = rmsnorm_linear(value,a,w) if mode=="norm" else stack.project(value,0,3)
                params = (*stack.edges,w) if mode=="norm" else stack.edges
            return y[:tokens], *torch.autograd.grad(y[:tokens], (x,*params),dy)
        actual = run(x)
        expected = run(torch.nn.functional.pad(x,(0,0,0,-tokens%128)))
        for u,v in zip(actual,expected,strict=True):
            assert torch.isfinite(u).all()
            torch.testing.assert_close(u,v,rtol=0,atol=0)
    assert owner is not None


@gpu
@pytest.mark.parametrize("m", [32768, 32769, 51200])
def test_large_prenorm_backward(m):
    """Check the fused grid and its tail fallback against FP32 autograd."""
    torch.manual_seed(112)
    x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
    dz = torch.randn_like(x)
    gain = torch.randn(1024, device="cuda")
    gain[::4] = 0
    x[::257] = 0
    inv = (x.float().square().mean(-1) + EPS).rsqrt()
    dx, dg = _norm_vjp(x, gain, inv, dz, True, True)
    xf = x.float().requires_grad_()
    gain.requires_grad_()
    y = torch.nn.functional.rms_norm(xf, (1024,), gain, EPS)
    rx, rg = torch.autograd.grad(y, (xf, gain), dz.float())
    assert dx.dtype == torch.bfloat16 and dg.dtype == torch.float32
    assert (dx.float() - rx.bfloat16()).norm() < 1e-4 * rx.norm()
    assert (dg - rg).norm() < 2e-6 * rg.norm()
    assert torch.equal(dx, _norm_vjp(x, gain, inv, dz, True, False)[0])
