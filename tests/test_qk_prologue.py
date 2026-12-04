"""Numerical and saved-state contracts for the Q/K prologue."""

from itertools import product

import pytest
import torch

from rtx import qknorm_rope_scale
from rtx.formats.qk_mxfp8 import QKMXFP8Tensor


_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_WIDTHS = (32, 64, 128)
_LAYOUTS = ("THD", "BHSD", "BSHD")
_WIDTH_DTYPES = tuple(product(_WIDTHS, _DTYPES))
_EPS = 1.3e-5


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    return request.param


def _inputs(width, dtype, layout, device, *, degenerate=False):
    generator = torch.Generator(device=device).manual_seed(415)

    def randn(shape):
        return torch.randn(shape, generator=generator, device=device)

    def features(length, heads):
        # Preserve an arbitrary channel stride and cover nonaligned row counts.
        shape = (length, heads, 2 * width)
        if layout == "BHSD":
            shape = (2, heads, length, 2 * width)
        elif layout == "BSHD":
            shape = (2, *shape)
        return randn(shape).to(dtype)[..., ::2]

    def tables(length, *, keys=False):
        if layout == "THD":
            shape = (length, 1, width // 2)
        elif keys:
            shape = (2, 1, length, width // 2)
        else:
            shape = (length, width // 2)
        angles = randn(shape)
        return angles.sin(), angles.cos()

    cross_attention = layout != "THD"
    q = features(5, 4)
    k = features(7 if cross_attention else 5, 2)
    weight = 0.75 + 0.5 * randn((2, 1, width)).sigmoid()
    log_scale = 0.2 * randn((4, 1, 1))
    s, c = tables(5)
    if degenerate:
        weight[..., ::7] = 0
        s[..., ::5] = 0
        c[..., ::5] = 0
    key_tables = tables(7, keys=True) if cross_attention else ()
    return tuple(t.requires_grad_() for t in (q, k, weight, log_scale, s, c, *key_tables))


def _run(leaves, layout, *, eps=_EPS, **kwargs):
    q, k, weight, log_scale, s, c, *key_tables = leaves
    keys = dict(zip(("k_sin", "k_cos"), key_tables, strict=True)) if key_tables else {}
    return qknorm_rope_scale(
        q, k, weight, log_scale, s, c, eps=eps,
        dense_layout="BHSD" if layout == "THD" else layout,
        tuning_policy=False, **keys, **kwargs,
    )


def _reference(leaves, layout, eps=_EPS):
    q, k, weight, log_scale, sin, cos, *key_tables = leaves

    def branch(source, weight, s, c):
        # Normalize with an explicit FP32 denominator, then rotate by multiplying
        # the original vector and its signed half-swap with the two angle tables.
        source = source.float()
        normalized = source / (source.square().mean(-1, keepdim=True) + eps).sqrt()
        affine = normalized * weight
        half = affine.shape[-1] // 2
        signed_swap = torch.cat((-affine[..., half:], affine[..., :half]), dim=-1)
        if layout == "THD":
            small_s, small_c = s, c
        else:
            small_s = s.reshape(-1, source.shape[2 if layout == "BHSD" else 1], half)
            small_c = c.reshape_as(small_s)
            head_axis = 1 if layout == "BHSD" else 2
            small_s, small_c = small_s.unsqueeze(head_axis), small_c.unsqueeze(head_axis)
        return affine * torch.cat((small_c, small_c), dim=-1) + signed_swap * torch.cat(
            (small_s, small_s), dim=-1
        )

    query = branch(q, weight[0], sin, cos)
    if layout == "BHSD":
        query_gain = log_scale.exp().unsqueeze(0)
    else:
        gain = log_scale.exp().reshape(1, -1, 1)
        query_gain = gain.unsqueeze(0) if layout == "BSHD" else gain
    return query * query_gain, branch(k, weight[1], *(key_tables or (sin, cos)))


def _grads(outputs, inputs, upstream):
    return torch.autograd.grad(outputs, inputs, upstream)


def _upstream(outputs, dtype):
    generator = torch.Generator(device=outputs[0].device).manual_seed(101)
    return tuple(
        torch.randn(t.shape, device=t.device, dtype=dtype, generator=generator).to(t.dtype)
        for t in outputs
    )


@pytest.mark.parametrize("width,dtype", _WIDTH_DTYPES)
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_dense_forward_and_gradients(device, width, dtype, layout):
    leaves = _inputs(width, dtype, layout, device)
    reference_leaves = tuple(t.detach().requires_grad_() for t in leaves)
    actual = _run(leaves, layout)
    expected = tuple(t.to(dtype) for t in _reference(reference_leaves, layout))
    upstream = _upstream(expected, dtype)
    for result, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, target)
    for result, target in zip(
        _grads(actual, leaves, upstream), _grads(expected, reference_leaves, upstream), strict=True,
    ):
        if result.dtype == torch.float32:
            torch.testing.assert_close(result, target, rtol=2e-5, atol=3e-5)
        else:
            torch.testing.assert_close(result, target)


def _assert_relative_error(actual, expected, *, rms, maximum):
    actual, expected = actual.float(), expected.float()
    error = (actual - expected).abs()
    assert error.norm() <= rms * expected.norm() + 2e-5
    assert error.max() <= maximum * expected.abs().max() + 2e-5


@pytest.mark.parametrize("width,dtype", _WIDTH_DTYPES)
@pytest.mark.parametrize("state", ("input", "output"))
def test_mxfp8_forward_and_gradients(device, width, dtype, state):
    layout = _LAYOUTS[_WIDTHS.index(width)]
    leaves = _inputs(width, dtype, layout, device)
    reference_leaves = tuple(t.detach().requires_grad_() for t in leaves)
    packed = _run(leaves, layout, output_format="mxfp8", backward_state=state)
    expected = _reference(reference_leaves, layout)
    for result, target in zip(packed, expected, strict=True):
        assert isinstance(result, QKMXFP8Tensor)
        assert result.dtype == dtype and result.shape == target.shape
        assert result.payload.dtype == torch.float8_e4m3fn
        assert result.scales.dtype == torch.uint8
        assert result.scales.shape == (*target.shape[:-1], width // 32)
    actual = tuple(result.dequantize(torch.float32) for result in packed)
    upstream = _upstream(expected, dtype)
    for result, target in zip(actual, expected, strict=True):
        _assert_relative_error(result, target, rms=0.04, maximum=0.07)
    actual_grads = _grads(actual, leaves, upstream)
    expected_grads = _grads(expected, reference_leaves, upstream)
    for i, (result, target) in enumerate(zip(actual_grads, expected_grads, strict=True)):
        if state == "input" and i >= 2:
            torch.testing.assert_close(result, target, rtol=2e-5, atol=3e-5)
        elif state == "output" and i == 3:
            # One scalar per query head can have severe cancellation. The
            # output-state log-gain derivative is exactly the dot product of
            # the real upstream gradient and the stored, decoded query.
            head_axis = 2 if layout == "BSHD" else 1
            axes = tuple(axis for axis in range(actual[0].ndim) if axis != head_axis)
            packed_dot = (upstream[0].float() * actual[0].detach()).sum(axes).reshape_as(result)
            torch.testing.assert_close(result, packed_dot, rtol=1e-5, atol=3e-5)
        else:
            _assert_relative_error(result, target, rms=0.075, maximum=0.12)


def test_mxfp8_input_state_handles_singular_affine_and_rope(device):
    leaves = _inputs(64, torch.float32, "THD", device, degenerate=True)
    reference_leaves = tuple(t.detach().requires_grad_() for t in leaves)
    actual = tuple(
        tensor.dequantize() for tensor in _run(
            leaves, "THD", output_format="mxfp8", backward_state="input",
        )
    )
    expected = _reference(reference_leaves, "THD")
    upstream = _upstream(expected, torch.float32)
    targets = _grads(expected, reference_leaves, upstream)
    gradients = _grads(actual, leaves, upstream)
    for source, result, reference, go, gradient, target in zip(
        leaves[:2], actual, expected, upstream, gradients[:2], targets[:2], strict=True,
    ):
        inverse_rms = (source.square().mean(-1, keepdim=True) + _EPS).rsqrt()
        projection_change = (go * (result - reference)).mean(-1, keepdim=True)
        corrected = target - source * inverse_rms.square() * projection_change
        torch.testing.assert_close(gradient, corrected, rtol=2e-5, atol=2e-6)
    for gradient, target in zip(gradients[2:], targets[2:], strict=True):
        torch.testing.assert_close(gradient, target, rtol=2e-5, atol=3e-5)


def test_mxfp8_output_state_rejects_singular_affine_on_cpu():
    leaves = _inputs(32, torch.float32, "THD", "cpu", degenerate=True)
    q, _ = _run(leaves, "THD", output_format="mxfp8", backward_state="output")
    with pytest.raises(RuntimeError, match="backward_state='input'"):
        q.dequantize().sum().backward()


@pytest.mark.parametrize("state", ("input", "output"))
def test_mxfp8_saved_state(device, state):
    leaves = _inputs(32, torch.bfloat16, "THD", device)
    saved = []

    def capture(tensor):
        saved.append(tensor.data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(capture, lambda tensor: tensor):
        packed = _run(leaves, "THD", output_format="mxfp8", backward_state=state)
    for source, output in zip(leaves[:2], packed, strict=True):
        assert (source.data_ptr() in saved) == (state == "input")
        assert output.payload.data_ptr() in saved
        assert output.scales.data_ptr() in saved


def test_mxfp8_scale_codes_at_round_up_boundary(device):
    width = 128
    source = torch.ones((3, 1, width), device=device)
    base = torch.tensor(896.0, device=device)
    next_float = torch.nextafter(base, torch.full_like(base, torch.inf))
    gain = torch.stack((torch.zeros_like(base), base, next_float, 2 * base)).repeat_interleave(32)
    weight = gain.expand(2, 1, width)
    q_log_scale = torch.full((1, 1, 1), 0.6931471805599453, device=device)
    sin = torch.zeros((1, width // 2), device=device)
    cos = torch.ones_like(sin)
    q, k = _run((source, source, weight, q_log_scale, sin, cos), "THD", eps=3.0, output_format="mxfp8")
    for result, codes in ((q, (1, 128, 129, 129)), (k, (1, 127, 128, 128))):
        expected = torch.tensor(codes, device=device, dtype=torch.uint8).expand(3, 1, -1)
        torch.testing.assert_close(result.scales, expected, rtol=0, atol=0)
        assert (result.payload.float()[..., :32] == 0).all()


@pytest.mark.parametrize("output_format", ("dense", "mxfp8"))
def test_qk_prologue_fullgraph_training(output_format):
    leaves = _inputs(64, torch.bfloat16, "THD", "cpu")

    def step(*leaves):
        q, k = _run(leaves, "THD", output_format=output_format)
        if output_format == "mxfp8":
            return q.dequantize(torch.float32), k.dequantize(torch.float32)
        return q, k

    compiled = torch.compile(step, fullgraph=True, backend="aot_eager")
    actual = compiled(*leaves)
    expected = step(*leaves)
    upstream = _upstream(expected, torch.bfloat16)
    actual_grads = _grads(actual, leaves, upstream)
    expected_grads = _grads(expected, leaves, upstream)
    for result, target in zip(actual + actual_grads, expected + expected_grads, strict=True):
        torch.testing.assert_close(result, target)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qk_prologue_cuda_graph_replay():
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        leaves = _inputs(64, torch.bfloat16, "THD", "cuda")
        upstream = _upstream(leaves[:2], torch.bfloat16)

        def step():
            packed = _run(leaves, "THD", output_format="mxfp8", backward_state="input")
            outputs = tuple(t.dequantize(torch.float32) for t in packed)
            return outputs + _grads(outputs, leaves, upstream)

        step()
        with torch.cuda.graph(graph, stream=stream):
            captured = step()
        with torch.no_grad():
            leaves[0].add_(0.25)
        graph.replay()
        expected = step()
        for result, target in zip(captured, expected, strict=True):
            torch.testing.assert_close(result, target)


def test_module_checkpoint_and_query_initial_scale():
    from rtx import RMSNormRoPEScale

    layer = RMSNormRoPEScale(4, 64)
    torch.testing.assert_close(layer.scales.exp(), torch.full((4, 1, 1), 0.125))
    value = torch.linspace(-1, 1, 128).reshape_as(layer.rmsnorm_weight)
    with torch.no_grad():
        layer.rmsnorm_weight.copy_(value)
    layer.bfloat16()
    torch.testing.assert_close(layer.rmsnorm_weight, value, rtol=0, atol=0)
    checkpoint = {k: v.bfloat16() for k, v in layer.state_dict().items()}
    layer.load_state_dict(checkpoint, assign=True)
    assert all(t.dtype == torch.float32 for t in layer.parameters())


@pytest.mark.parametrize("output_format", ("dense", "mxfp8"))
def test_empty_cross_query_trains_key(device, output_format):
    leaves = _inputs(64, torch.bfloat16, "THD", device)
    q, k, w, log_scales, sin, cos = leaves
    query = q[:0].detach().requires_grad_()
    out, keys = qknorm_rope_scale(query, k, w, log_scales, sin[:0], cos[:0],
                                  k_sin=sin, k_cos=cos, output_format=output_format, tuning_policy=False)
    if output_format == "mxfp8":
        out, keys = out.dequantize(), keys.dequantize()
    (out.sum() + keys.sum()).backward()
    assert query.grad is not None and query.grad.numel() == 0
    assert k.grad is not None and k.grad.abs().sum() > 0
    torch.testing.assert_close(log_scales.grad, torch.zeros_like(log_scales))


@pytest.mark.parametrize("mx", (True, False))
def test_prologue_registered_forward(device, mx):
    from rtx.qk_prologue import _forward

    q, _, weight, _, sin, cos = _inputs(64, torch.bfloat16, "THD", device)
    args = (q.detach(), weight[0].detach().expand(q.shape[1], -1),
            sin.detach().squeeze(1), cos.detach().squeeze(1), _EPS, mx, "off")
    torch.library.opcheck(_forward, args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("forward_form", ["direct", "fold"])
@pytest.mark.parametrize("state", ["dense", "mxfp8_output", "mxfp8_input"])
def test_structural_schedules_match_cpu_with_head_and_token_tails(monkeypatch, forward_form, state):
    from rtx.autotune import qk_prologue as tuning

    # Both branches have a tail in a four-head group; their token lengths also
    # differ. Every RoPE table, input and query gain has a non-unit stride.
    monkeypatch.setattr(tuning, "select_config", lambda *a, **kw: tuning.QKPrologueConfig(4, 4, 4, forward_form))
    monkeypatch.setattr(tuning, "select_backward_config",
                        lambda *a, **kw: tuning.QKPrologueConfig(4, 4, 4, "grouped"))
    rng = torch.Generator().manual_seed(71)
    def normal(*shape):
        return torch.randn(shape, generator=rng)
    q = normal(11, 7, 128)[..., ::2]
    k = normal(9, 3, 128)[..., ::2]
    w = (normal(2, 1, 128).sigmoid() + 0.5)[..., ::2]
    log = (normal(14, 1, 1) * .25)[::2]
    a, b = normal(11, 64), normal(9, 64)
    inputs = (q, k, w, log, a.sin()[..., ::2], a.cos()[..., ::2],
              b.sin()[..., ::2], b.cos()[..., ::2])

    def on_device(t, device):
        out = torch.empty_strided(t.shape, t.stride(), device=device, dtype=t.dtype)
        return out.copy_(t).requires_grad_()

    def run(device):
        leaves = tuple(on_device(t, device) for t in inputs)
        fmt = "dense" if state == "dense" else "mxfp8"
        out = qknorm_rope_scale(*leaves[:6], k_sin=leaves[6], k_cos=leaves[7],
                                output_format=fmt, backward_state="input" if state.endswith("input") else "output")
        ys = tuple(o.dequantize() for o in out) if fmt == "mxfp8" else out
        upstream = tuple(u.to(device) for u in grads)
        return tuple(y.detach().cpu() for y in ys + torch.autograd.grad(ys, leaves, upstream))

    grads = (normal(*q.shape), normal(*k.shape))
    for cpu, cuda in zip(run("cpu"), run("cuda"), strict=True):
        torch.testing.assert_close(cpu, cuda, rtol=1e-4, atol=4e-5)


@pytest.mark.parametrize("active", ["weight", "log_gain"])
def test_parameter_only_gradient(device, active):
    leaves = list(_inputs(32, torch.float32, "THD", device))
    index = 2 if active == "weight" else 3
    leaves = [x.detach().requires_grad_(i == index) for i, x in enumerate(leaves)]
    got = _run(leaves, "THD")
    expected = _reference(leaves, "THD")
    upstream = _upstream(got, torch.float32)
    # K has no dependency on the query log gain.
    loss = sum((y * g).sum() for y, g in zip(got, upstream))
    ref_loss = sum((y * g).sum() for y, g in zip(expected, upstream))
    actual, = torch.autograd.grad(loss, leaves[index])
    target, = torch.autograd.grad(ref_loss, leaves[index])
    torch.testing.assert_close(actual, target, rtol=1e-5, atol=3e-5)


@pytest.mark.parametrize("option,value", [
    ("output_format", "fp8"), ("backward_state", "inverse"), ("dense_layout", "THD"),
    ("eps", 0.), ("tuning_policy", "fast"),
])
def test_layer_validates_options_at_construction(option, value):
    from rtx import RMSNormRoPEScale

    with pytest.raises((ValueError, TypeError), match=option):
        RMSNormRoPEScale(3, 32, **{option: value})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("fmt,layout", [("dense", "BSHD"), ("mxfp8", "BHSD")])
def test_layer_inductor_strided_training(fmt, layout, monkeypatch):
    from rtx import RMSNormRoPEScale

    layer = RMSNormRoPEScale(4, 64, device="cuda", output_format=fmt, dense_layout=layout,
                             initial_scale=1.0, tuning_policy=False)
    q, k, _, _, s, c, ks, kc = _inputs(64, torch.bfloat16, layout, "cuda")
    leaves = (q, k, s, c, ks, kc, *layer.parameters())
    calls = []
    output_buffers = []
    launch = torch._rtx_qk_prologue_forward

    def observed(x, affine, sin, cos, *gain, **kwargs):
        calls.append((x.data_ptr(), sin.data_ptr(), x.stride(), sin.stride()))
        output_buffers.append(set(kwargs) & {"payload", "scales", "rstd"})
        return launch(x, affine, sin, cos, *gain, **kwargs)

    monkeypatch.setattr(torch, "_rtx_qk_prologue_forward", observed)

    def run(query, key, qs, qc, ks, kc):
        outs = layer(query, key, qs, qc, k_sin=ks, k_cos=kc)
        if fmt == "mxfp8":
            return outs[0].dequantize(), outs[1].dequantize()
        return outs

    compiled = torch.compile(run, fullgraph=True, dynamic=False)
    targets = run(*leaves[:6])
    upstream = _upstream(targets, q.dtype)
    expected = torch.autograd.grad(targets, leaves, upstream)
    for _ in range(2):
        outs = compiled(*leaves[:6])
        grads = torch.autograd.grad(outs, leaves, upstream)
        for got, target in zip((*outs, *grads), (*targets, *expected), strict=True):
            torch.testing.assert_close(got, target, atol=3e-5, rtol=2e-5)
    # Non-unit channel strides, physical BHSD, and batch-broadcast tables must
    # reach the actual compiled launcher as views of their caller's storage.
    for x, table in ((q, s), (k, ks)):
        strides = (x.transpose(1, 2) if layout == "BHSD" else x).stride()
        matches = [row for row in calls if row[:2] == (x.data_ptr(), table.data_ptr())]
        assert matches and all(row[2] == strides for row in matches)
        if table.ndim == 2:
            assert all(row[3][0] == 0 for row in matches)

    output_buffers.clear()
    with torch.no_grad():
        for got, target in zip(compiled(*leaves[:6]), targets, strict=True):
            torch.testing.assert_close(got, target)
    live = {"payload", "scales"} if fmt == "mxfp8" else {"payload"}
    assert output_buffers == [live, live]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("active", ["weight", "gain"])
def test_inductor_parameter_only_gradients(active):
    from rtx import RMSNormRoPEScale

    layer = RMSNormRoPEScale(3, 32, tuning_policy=False, device="cuda")
    layer.rmsnorm_weight.requires_grad_(active == "weight")
    layer.scales.requires_grad_(active == "gain")
    trainable = next(p for p in layer.parameters() if p.requires_grad)
    q = torch.randn(11, 3, 32, device="cuda")
    angle = torch.randn(11, 16, device="cuda")
    args = (q, q, angle.sin(), angle.cos())
    delta = torch.randn_like(q)
    eager, _ = layer(*args)
    expected, = torch.autograd.grad(eager, trainable, delta)
    query, _ = torch.compile(layer, fullgraph=True)(*args)
    actual, = torch.autograd.grad(query, trainable, delta)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-5)


def test_layer_dynamic_sequence_length_reuses_graph():
    from torch._dynamo.testing import CompileCounterWithBackend
    from rtx import RMSNormRoPEScale

    layer = RMSNormRoPEScale(3, 32, output_format="mxfp8")
    backend = CompileCounterWithBackend("aot_eager")

    def loss(q, sin, cos):
        query, key = layer(q, q, sin, cos)
        return (query.dequantize() + key.dequantize()).sum()

    compiled = torch.compile(loss, backend=backend, fullgraph=True, dynamic=True)
    for length in (7, 11):
        q = torch.randn(2, 3, length, 32, requires_grad=True)
        angles = torch.randn(length, 16)
        args = q, angles.sin(), angles.cos()
        inputs = (q, *layer.parameters())
        expected = torch.autograd.grad(loss(*args), inputs)
        actual = torch.autograd.grad(compiled(*args), inputs)
        torch.testing.assert_close(actual, expected)
        if length == 7:
            warm_frames = backend.frame_count
        else:
            assert backend.frame_count == warm_frames
