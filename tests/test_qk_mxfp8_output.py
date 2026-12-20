"""Direct corrected O stores and the three tiled consumers."""
from dataclasses import replace

import pytest
import torch
import triton
import triton.language as tl

import rtx
from rtx._qk_mxfp8_pv import _mx_pv_forward_packed, _pv_residual
from rtx.kernels.qk_mxfp8_output import load_output, output_linear, store_output
from rtx.kernels.qk_mxfp8_projection import dgrad_zero_dq
from tests.test_mxfp8_self_attention import _case, _check, _functional, cuda


@pytest.fixture(scope="module", autouse=True)
def _isolate_compiled_variants():
    # These fullgraph tests and the self-attention suite specialize the same
    # forward method. Keep their independent shape matrices out of each
    # other's Dynamo cache without relaxing the production recompile limit.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def test_storage_config():
    assert rtx.MXFP8AttentionConfig().output_storage == "bf16"
    with pytest.raises(ValueError, match="output_storage"):
        rtx.MXFP8AttentionConfig(output_storage="invalid")


def _decode(p, scales, corr):
    # Independent arithmetic oracle. The negative correction at a power
    # of two is in steps of the preceding binade (except at min normal).
    y = p.view(torch.float8_e4m3fn).float()
    c = torch.stack((corr & 15, corr >> 4), -1).flatten(-2).float() - 8
    exponent = y.abs().log2().floor()
    exponent -= ((y.abs() == exponent.exp2()) & (c < 0)).float()
    step = (exponent.clamp_min(-6) - 7).exp2()
    refined = torch.copysign(y.abs() + c * step, y)
    return (refined * (scales.float() - 127).exp2().repeat_interleave(32, -1)).bfloat16()


@triton.jit
def _roundtrip(X, O, OS, C, Y):
    row = tl.arange(0, 16)
    offset = row[:, None] * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + offset)
    store_output(O, OS, C, x, row, row < 16, 16, 128)
    tl.debug_barrier()
    y = load_output(O, OS, C, row, 0, row < 16, 128, 16, 128)
    tl.store(Y + offset, y)


@cuda
def test_correction_midpoints_transitions_and_underflow():
    # Force unit scale for every nonzero group. Include ties with both
    # signs, the E4M3 subnormal interval and the bottom of the E4M7 grid.
    x = torch.tensor([448., -448., 1., -1., 1.0625, -1.0625, 1.9375, -1.9375,
                      1.9921875, -1.9921875, 2.**-6, 2.**-7, 2.**-11, -2.**-13,
                      2.**-14, -3.*2.**-14], device="cuda").repeat(16, 8)
    x[0].zero_()
    o = x.new_empty(x.shape, dtype=torch.uint8)
    s = o.new_empty((16, 4))
    c = o.new_empty((16, 64))
    y = torch.empty_like(x, dtype=torch.bfloat16)
    _roundtrip[(1,)](x, o, s, c, y)
    expected = x.bfloat16()
    expected[:, 14::16] = 0.
    expected[1:, 15::16] = -2.**-12
    assert torch.equal(_decode(o, s, c), expected)
    assert torch.equal(y, expected)


@cuda
@pytest.mark.parametrize("d,causal,embed", [(64, False, 523), (128, True, 1024)])
def test_producer_and_consumers(d, causal, embed):
    torch.manual_seed(319)
    t = 259
    cu = torch.tensor([0, 31, 31, 128, t], dtype=torch.int32, device="cuda")

    def packed(h):
        p = (torch.randn(t, h, d, device="cuda") * 32).to(torch.float8_e4m3fn)
        return p.view(torch.uint8), p.new_full((t, h, d // 32), 122, dtype=torch.uint8)

    args = (*packed(8), *packed(2), *packed(2), cu, cu, 131, d**-.5, causal, True, 0, 0, False)
    ref, max_ref, inv_ref = _mx_pv_forward_packed(*args)
    o, maximum, inv, scales, corr = _pv_residual(*args)
    decoded = _decode(o, scales, corr)
    torch.testing.assert_close(maximum, max_ref)
    torch.testing.assert_close(inv, inv_ref)
    _check((decoded,), (ref,), 1e-5)
    w = torch.randn(embed, 8*d, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(t, embed, device="cuda", dtype=torch.bfloat16)
    y = output_linear(o, scales, corr, w, False)
    dw = output_linear(o, scales, corr, dy, True)
    added = output_linear(o, scales, corr, w, False, dy)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        x = decoded.flatten(1).float()
        _check((added,), ((x @ w.T.float() + dy.float()).bfloat16(),), .0003)
        _check((y, dw), ((x @ w.T.float()).bfloat16(), (dy.T.float() @ x).bfloat16()), .0003)
    finally:
        torch.set_float32_matmul_precision(previous)
    expected = dgrad_zero_dq(dy, w, decoded, cu, 131, True)
    actual = dgrad_zero_dq(dy, w, o, cu, 131, True, scales, corr)
    for i in (0, 1, 3):
        assert torch.equal(actual[i].view(torch.uint8), expected[i].view(torch.uint8))
    _check((actual[2],), (expected[2],), 1e-6)
    if d == 64:
        torch.library.opcheck(_pv_residual, args)
        torch.library.opcheck(output_linear, (o, scales, corr, w, False))
        torch.library.opcheck(output_linear, (o, scales, corr, dy, True))
        torch.library.opcheck(output_linear, (o, scales, corr, w, False, dy))
        torch.library.opcheck(dgrad_zero_dq, (dy, w, o, cu, 131, True, scales, corr))


@cuda
@pytest.mark.parametrize("hk,d,causal,layout", [
    (8, 64, False, "combined"), (2, 64, True, "separate"),
    (8, 128, True, "separate"), (2, 128, False, "combined"),
])
def test_packed_state_and_full_backward(hk, d, causal, layout):
    m, x, kw = _case(hk, d, causal)
    m.config = replace(m.config, qkv_projection=layout)
    dy = torch.randn_like(x)
    leaves = (x, *m.parameters())

    def run():
        sizes = {}
        def save(tensor):
            storage = tensor.untyped_storage()
            sizes[storage.data_ptr()] = storage.nbytes()
            return tensor.detach()
        with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
            y = m(x, **kw)
        return (y.detach(), *torch.autograd.grad(y, leaves, dy)), sum(sizes.values())

    ref, dense_bytes = run()
    m.config = replace(m.config, output_storage="mxfp8_residual")
    actual, packed_bytes = run()
    assert dense_bytes - packed_bytes == len(x) * 8 * d * 15 // 32
    _check(actual, ref, .005)
    with torch.no_grad():
        assert torch.equal(_functional(m, x, kw), actual[0])


@cuda
@pytest.mark.parametrize("layout,hk,d", [("combined", 8, 64), ("separate", 2, 128)])
def test_fullgraph_and_two_outstanding_forwards(layout, hk, d):
    m, x, kw = _case(hk, d, hk == 2)
    m.config = replace(m.config, qkv_projection=layout, output_storage="mxfp8_residual")
    compiled = torch.compile(m, fullgraph=True, dynamic=False)
    dy = torch.randn_like(x)
    leaves = (x, *m.parameters())
    other = dict(kw, cu_seqlens=kw["cu_seqlens"].new_tensor([0, 128, 128, 193, 256]))
    for model in (m, compiled):
        first = model(x, **kw)
        model(-x, **other)
        second = model(x, **other)
        outputs = (first, second, *torch.autograd.grad((first, second), leaves, (dy, dy)))
        if model is m:
            ref = outputs
        else:
            _check(outputs, ref, .02)


@cuda
@pytest.mark.parametrize("layout", ["separate", "combined"])
def test_fused_residual_and_gradient(layout):
    layer, x, kw = _case()
    skip = torch.randn_like(x, requires_grad=True)
    dy = torch.randn_like(x)
    leaves = (skip, x, *layer.parameters())
    with pytest.raises(ValueError, match="residual"):
        layer(x, residual=skip[:1], **kw)
    layer.config = replace(layer.config, qkv_projection=layout)
    ref = layer(x, residual=skip, **kw)
    grads = torch.autograd.grad(ref, leaves, dy)
    layer.config = replace(layer.config, output_storage="mxfp8_residual")
    y = layer(x, residual=skip, **kw)
    actual = torch.autograd.grad(y, leaves, dy)
    assert torch.equal(actual[0], dy)
    _check((y, *actual), (ref, *grads))


@cuda
def test_balanced_cache_and_replay(tmp_path):
    layer, x, kw = _case(autotune="balanced", autotune_cache_dir=tmp_path)
    layer.autotune_(x, residual=x, **kw)
    layer.config = replace(layer.config, output_storage="mxfp8_residual")
    layer.autotune_(x, **kw)
    layer.autotune_(x, residual=x, **kw)
    assert len(layer._plans) == len(list(tmp_path.rglob("*.json"))) == 3
    dy = torch.randn_like(x)

    def step():
        y = layer(x, residual=x, **kw)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values = step()
        with torch.no_grad():
            x.normal_()
            dy.normal_()
            kw["cu_seqlens"].copy_(kw["cu_seqlens"].new_tensor([0, 128, 128, 193, 256]))
        graph.replay()
        _check(values, step())
    torch.cuda.current_stream().wait_stream(stream)


@cuda
@pytest.mark.parametrize("storage", ["mxfp8", "mxfp8_residual"])
def test_combined_backward_dispatch_with_refinement(storage):
    from rtx._qk_mxfp8_encoder import _group_backward

    # Use one K/V tile per head for opcheck's elementwise comparison.
    # Multi-owner atomic reductions are compared by norm in the layer tests.
    layer, x, kw = _case(8, 128, True)
    kw.update(cu_seqlens=kw["cu_seqlens"].new_tensor([0, 64, 128, 192, 256]), max_seqlen=64)
    layer.config = replace(layer.config, qkv_projection="combined", output_storage=storage)
    y = layer(x, **kw)
    state = tuple(t.detach() for t in y.grad_fn.saved_tensors)
    n = 1 if storage == "mxfp8" else 2
    args = (torch.randn_like(y), *state[:-n], kw["max_seqlen"], True, 0, *state[-n:])
    torch.library.opcheck(_group_backward, args)
    with pytest.raises(ValueError, match="packed O"):
        _group_backward(*args[:-1], state[-1][..., :-1].contiguous())


@cuda
def test_frozen_weight_and_input_state_with_table_gradients():
    layer, x, kw = _case(2, 64, True, "input")
    layer.requires_grad_(False)
    dy = torch.randn_like(x)
    kw["sin"].requires_grad_()
    kw["cos"].requires_grad_()
    leaves = (x, kw["sin"], kw["cos"])
    ref = torch.autograd.grad(layer(x, **kw), leaves, dy)
    layer.config = replace(layer.config, output_storage="mxfp8_residual")
    actual = torch.autograd.grad(layer(x, **kw), leaves, dy)
    _check(actual, ref, .005)


@pytest.mark.parametrize("cute", [False, True])
def test_restore_budget_covers_entire_bucket(cute):
    from rtx._qk_mxfp8_schedule import candidates, PLANS

    args = (1001, 4, 512, 64, 8, False, True)
    budget = 1024 * 512 * 2
    plans = {i for i, p in enumerate(PLANS) if p.restore_o and not p.local_dkv and p.cute == cute}
    assert len(plans) == 2
    assert plans <= set(candidates(*args, budget, combined=True, native_dw=True, cute=cute))
    assert not plans.intersection(candidates(*args, budget - 1, combined=True, native_dw=True, cute=cute))
    assert not plans.intersection(candidates(*args, budget, combined=True, cute=cute))
    assert not plans.intersection(candidates(*args[:-1], False, budget, native_dw=True, cute=cute))
    assert len(plans.intersection(candidates(*args, budget, native_dw=True, cute=cute))) == 1


def _rounded_rows(x):
    groups = x.float().unflatten(-1, (-1, 32))
    scales = torch.exp2((groups.abs().amax(-1, keepdim=True) / 448).log2().ceil().clamp_min(-126))
    return ((groups / scales).to(torch.float8_e4m3fn).float() * scales).flatten(-2)


@cuda
@pytest.mark.parametrize("d,hk,causal,embed", [(64, 8, False, 523), (128, 2, True, 1024)])
def test_native_pv_projection_and_backward_operands(d, hk, causal, embed):
    from rtx._qk_mxfp8_pv import _pv_mx
    from rtx.kernels.qk_mxfp8_output import restore_output

    torch.manual_seed(739)
    t = 259
    cu = torch.tensor([0, 31, 31, 128, t], dtype=torch.int32, device="cuda")

    def packed(h):
        p = (torch.randn(t, h, d, device="cuda") * 32).to(torch.float8_e4m3fn)
        return p.view(torch.uint8), p.new_full((t, h, d // 32), 122, dtype=torch.uint8)

    args = (*packed(8), *packed(hk), *packed(hk), cu, cu, 131, d**-.5, causal, True, 0, 0, False)
    ref, a, b = _mx_pv_forward_packed(*args)
    o, maximum, inv, scales = _pv_mx(*args)
    assert o.dtype == scales.dtype == torch.uint8
    assert o.shape == ref.shape and scales.shape == (t, 8, d//32)
    torch.testing.assert_close(maximum, a)
    torch.testing.assert_close(inv, b)
    decoded = (o.view(torch.float8_e4m3fn).float() *
               torch.exp2(scales.float()-127).repeat_interleave(32, -1)).bfloat16()
    assert torch.equal(restore_output(o, scales), decoded)
    _check((decoded,), (ref,), .032)
    w = torch.randn(embed, 8*d, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(t, embed, device="cuda", dtype=torch.bfloat16)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        x = decoded.flatten(1).float()
        for skip in (None, dy):
            # Repack a changed weight. No cached payload may outlive its value.
            w.normal_()
            y = output_linear(o, scales, None, w, False, skip)
            expected = x @ _rounded_rows(w).T
            if skip is not None:
                expected += skip.float()
            _check((y,), (expected.bfloat16(),), .0004)
        dw = output_linear(o, scales, None, dy, True)
        _check((dw,), ((dy.T.float() @ x).bfloat16(),), .0004)
    finally:
        torch.set_float32_matmul_precision(previous)
    actual = dgrad_zero_dq(dy, w, o, cu, 131, True, scales)
    expected = dgrad_zero_dq(dy, w, decoded, cu, 131, True)
    _check((actual[2],), (expected[2],), 1e-6)
    if d == 64:
        torch.library.opcheck(_pv_mx, args)
        torch.library.opcheck(output_linear, (o, scales, None, w, False, dy))
        torch.library.opcheck(restore_output, (o, scales))
        torch.library.opcheck(dgrad_zero_dq, (dy, w, o, cu, 131, True, scales))


@cuda
@pytest.mark.parametrize("layout,hk,d", [("separate", 2, 128), ("combined", 8, 64)])
def test_native_compiled_saved_state_and_restore(layout, hk, d):
    from rtx.self_attention import _run
    from rtx._qk_mxfp8_schedule import PANELS, PLANS

    m, x, kw = _case(hk, d, hk == 2)
    m.config = replace(m.config, qkv_projection=layout)
    dy = torch.randn_like(x)
    leaves = (x, *m.parameters())

    def step(model):
        y = model(x, residual=x, **kw)
        return y, *torch.autograd.grad(y, leaves, dy)

    def saved_bytes():
        storages = {}
        def save(t):
            storage = t.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
            return t.detach()
        with torch.autograd.graph.saved_tensors_hooks(save, lambda z: z):
            m(x, residual=x, **kw)
        return sum(storages.values())

    before = saved_bytes()
    m.config = replace(m.config, output_storage="mxfp8", max_extra_scratch_bytes=1 << 22)
    assert before - saved_bytes() == len(x)*8*d*31//32
    ref = step(m)
    _check(step(torch.compile(m, fullgraph=True, dynamic=False)), ref, .02)
    plan = next(i for i, p in enumerate(PLANS) if p.restore_o and not p.combined)
    y = _run(*m._arguments(x, **kw), PANELS, plan, residual=x)
    assert torch.equal(y, ref[0])
    _check(torch.autograd.grad(y, leaves, dy), ref[1:], .005)


@cuda
def test_native_tuner_and_changed_weights_on_replay(tmp_path):
    layer, x, kw = _case(autotune="balanced", autotune_cache_dir=tmp_path)
    layer.config = replace(layer.config, output_storage="mxfp8", max_extra_scratch_bytes=2**22)
    layer.autotune_(x, **kw)
    assert len(layer._plans) == 1
    dy = torch.randn_like(x)

    def step():
        y = layer(x, **kw)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        before = step()[0].detach()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values = step()
        with torch.no_grad():
            layer.out_proj.weight.neg_()
        graph.replay()
        assert torch.equal(values[0], -before)
        _check(values, step())
    torch.cuda.current_stream().wait_stream(stream)
