"""Projection-free packed attention, its training state and ordinary QKV views."""
from itertools import accumulate

import pytest
import torch

import rtx
from benchmarks.bench_rtx_fa4 import Case, input_data, oracle

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                          reason="requires SM120")
attention = rtx.mxfp8_flash_attention


def _meta():
    q = torch.empty(96, 8, 64, dtype=torch.bfloat16, device="meta", requires_grad=True)
    cu = torch.empty(3, dtype=torch.int32, device="meta")
    return q, dict(cu_seqlens_q=cu, max_seqlen_q=64)


def test_meta_partial_and_shared_offsets():
    q, kw = _meta()
    k = q[:, :2].detach()
    y = attention(q, k, k, **kw)
    assert y.shape == q.shape and y.dtype == q.dtype
    assert torch.autograd.grad(y.sum(), q)[0].dtype == q.dtype
    assert "mxfp8_flash_attention" in rtx.__all__
    with torch.no_grad():
        assert not attention(q, k, k, **kw).requires_grad


def test_reject_invalid_metadata_and_layout():
    q, kw = _meta()
    cu = kw["cu_seqlens_q"]
    for extra in [dict(cu_seqlens_k=cu), dict(max_seqlen_k=64), dict(max_seqlen_q=32),
                  dict(cu_seqlens_q=cu.long()), dict(max_seqlen_q=8193), dict(scale=float("nan")),
                  dict(cu_seqlens_k=cu[:2], max_seqlen_k=96)]:
        with pytest.raises(ValueError):
            attention(q, q, q, **(kw | extra))
    for bad in (q[:, :3], q.unsqueeze(0), q.transpose(0, 1), q[:0]):
        with pytest.raises(ValueError):
            attention(bad, bad, bad, **kw)
    with pytest.raises(ValueError, match="different token"):
        attention(q, q[:4], q[:4], **kw)
    with pytest.raises(ValueError, match="head rows"):
        attention(q, q.transpose(0, 1).contiguous().transpose(0, 1), q, **kw)
    wide = torch.empty_strided(q.shape, (2**25, 64, 1), device="meta", dtype=q.dtype)
    with pytest.raises(ValueError, match="source span"):
        attention(q, wide, q, **kw)
    with pytest.raises(TypeError, match="BF16"):
        attention(q.float(), q, q, **kw)
    with pytest.raises(TypeError):
        attention(q, q, q, **kw, causal=1)


def test_reject_packed_prologue_and_deterministic_training():
    from rtx.formats.qk_mxfp8 import make_qk_mxfp8_tensor
    q, kw = _meta()
    packed = make_qk_mxfp8_tensor(q.to(torch.float8_e4m3fn), q[..., :2].byte(), q.dtype)
    with pytest.raises(TypeError, match="ordinary BF16"):
        attention(packed, packed, q, **kw)
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="atomic"):
            attention(q, q, q, **kw)
        with torch.inference_mode():
            attention(q, q, q, **kw)
    finally:
        torch.set_deterministic_debug_mode(mode)


def _run(fn, leaves, dout, kw):
    y = fn(*leaves, **kw)
    return y, *torch.autograd.grad(y, leaves, dout)


def _check(actual, expected, limits):
    for a, b, limit in zip(actual, expected, limits, strict=True):
        assert a.dtype == torch.bfloat16 and a.shape == b.shape
        assert a.isfinite().all() and b.isfinite().all()
        difference = a.float() - b.float()
        assert difference.norm() <= limit * b.float().norm(), (
            difference.norm().item(), b.float().norm().item(), difference.abs().max().item())


@cuda
@pytest.mark.parametrize("hk,d", [(8,64), (2,64), (8,128), (2,128)])
@pytest.mark.parametrize("causal", [False, True])
def test_independent_packs_against_fp32(hk, d, causal):
    qs = (0, 1, 31, 32, 33, 63, 64, 127, 257)
    ks = (31, 0, 1, 33, 32, 64, 63, 257, 127)
    case = Case(True, qs, ks, 8, hk, d, causal, 1.0 if hk == 2 else None)
    leaves, dy, kw = input_data(case, 914)
    kw.update(max_seqlen_q=512, max_seqlen_k=320)
    dy = dy.transpose(0,1).contiguous().transpose(0,1)
    actual = _run(attention, leaves, dy, kw)
    _check(actual, oracle(case, leaves, dy), (.08, .12, .12, .12))
    n = 31 if causal else 1
    assert not actual[0][:n].count_nonzero() and not actual[1][:n].count_nonzero()
    assert not actual[2][:31].count_nonzero() and not actual[3][:31].count_nonzero()


@cuda
@pytest.mark.parametrize("hk,d,causal", [(8,64,False), (2,128,True)])
def test_split_qkv_compiled_replay_and_new_offsets(hk, d, causal):
    lengths = (0, 1, 64, 191)
    case = Case(True, lengths, lengths, 8, hk, d, causal)
    inputs, dy, kw = input_data(case, 123)
    fused = torch.cat(inputs, 1).detach().requires_grad_()
    cu = kw["cu_seqlens_q"]
    def step(x, offsets, dout):
        q, k, v = x.split((8, hk, hk), 1)
        y = compiled(q, k, v, cu_seqlens_q=offsets, max_seqlen_q=192, causal=causal)
        return y, *torch.autograd.grad(y, x, dout)[0].split((8, hk, hk), 1)

    compiled = torch.compile(attention, fullgraph=True, dynamic=False, options={"triton.cudagraphs":False})
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(fused, cu, dy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step(fused, cu, dy)
        for lens in (lengths, lengths[::-1], (64,)*4):
            cu.copy_(torch.tensor(list(accumulate(lens, initial=0)), dtype=cu.dtype))
            dy.normal_()
            graph.replay()
            ref = oracle(Case(True, lens, lens, 8, hk, d, causal), fused.split((8,hk,hk),1), dy)
            _check(actual, ref, (.08, .12, .12, .12))
    stream.synchronize()


@cuda
def test_partial_gradients_broadcast_and_saved_storage():
    case = Case(True, (65,63), (65,63), 8, 2, 64, False)
    inputs, dy, kw = input_data(case, 777)
    grad = dy.new_ones(()).expand_as(dy)
    ref = _run(attention, inputs, grad, kw)
    for i in range(3):
        saved = []
        leaves = [x.detach().requires_grad_(j == i) for j,x in enumerate(inputs)]
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            y = attention(*leaves, **kw)
        assert [t.data_ptr() for t in saved if t.dtype == torch.bfloat16] == [y.data_ptr()]
        assert len([t for t in saved if t.dtype == torch.uint8]) == 6
        dx, = torch.autograd.grad(y.sum(), leaves[i])
        _check((dx,), (ref[1+i],), (.001,))


@cuda
def test_backward_opcheck_and_unprojected_gradient():
    from rtx._mxfp8_flash_attention import _backward
    from rtx._qk_mxfp8_projected import _projected_qkv
    from rtx._qk_mxfp8_schedule import PANELS

    case = Case(True, (31, 33), (31, 33), 8, 8, 64, False)
    leaves, dy, kw = input_data(case, 954)
    cu = kw["cu_seqlens_q"]
    # Explicit independent offsets exercise the original Triton backward op.
    y = attention(*leaves, **(kw | dict(cu_seqlens_k=cu.clone(), max_seqlen_k=33)))
    # Check the internal first-order VJP without requesting double backward.
    args = (dy, *(t.detach() for t in y.grad_fn.saved_tensors), 33, 33, False, 1/8)
    result = torch.library.opcheck(_backward, args)
    assert all(v == "SUCCESS" for v in result.values())
    dq, dk, dv = _backward(*args)
    assert dq.dtype == torch.float32 and dk.dtype == dv.dtype == torch.bfloat16
    # A real external output projection supplies dO to this API. The fused
    # path computes dO inside its backward from the same weight and tangent.
    weight = torch.randn(384, 512, device=y.device, dtype=y.dtype, requires_grad=True)
    dz = torch.randn(len(y), 384, device=y.device, dtype=y.dtype)
    z = torch.nn.functional.linear(y.flatten(1), weight)
    ref = _projected_qkv(*leaves, weight, None, None, None, None, cu, 33,
                         eps=1e-5, state="input", tuning_policy=False, causal=False, schedule=PANELS)
    params = (*leaves, weight)
    _check((z, *torch.autograd.grad(z, params, dz)), (ref, *torch.autograd.grad(ref, params, dz)),
           (0., .001, .001, .001, 0.))


@cuda
def test_disjoint_slots_no_visible_pairs():
    case = Case(True, (65, 0), (0, 35), 8, 8, 64, True)
    inputs, dy, kw = input_data(case, 891)
    for t in _run(attention, inputs, dy, kw):
        assert not t.count_nonzero()


@cuda
def test_checkpointed_autocast_update():
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(17)
    x = torch.randn(128, 256, device="cuda")
    cu = torch.tensor([0, 31, 128], device="cuda", dtype=torch.int32)
    proj = torch.nn.Linear(256, 12 * 64, device="cuda", bias=False)
    optimizer = torch.optim.AdamW(proj.parameters(), lr=1e-3)

    def forward(x):
        q, k, v = proj(x).view(128, 12, 64).split((8, 2, 2), 1)
        return attention(q, k, v, cu_seqlens_q=cu, max_seqlen_q=97)

    for _ in range(2):
        before = proj.weight.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = forward(x)
            y = checkpoint(forward, x, use_reentrant=False)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
        expected, = torch.autograd.grad(ref.float().square().mean(), proj.weight)
        y.float().square().mean().backward()
        assert (proj.weight.grad - expected).norm() <= 0.002 * expected.norm()
        optimizer.step()
        assert proj.weight.isfinite().all() and not torch.equal(before, proj.weight)


@pytest.mark.parametrize('d', [64, 128])
def test_cute_default_and_independent_fallback(d, monkeypatch):
    from rtx import _mxfp8_cute as mx
    from rtx import _mxfp8_flash_attention as api

    calls = []
    monkeypatch.setattr(mx, 'attention', lambda *a, **kw: calls.append(kw['mode']))
    monkeypatch.setattr(api, 'panels', lambda *a: calls.append('triton'))
    q = torch.empty(96, 8, d, dtype=torch.bfloat16, device='meta')
    cu = torch.empty(3, dtype=torch.int32, device='meta')
    kw = dict(cu_seqlens_q=cu, max_seqlen_q=64)
    attention(q, q, q, **kw)
    attention(q, q, q, **kw, cu_seqlens_k=cu, max_seqlen_k=64, causal=True)
    attention(q, q, q, **kw, cu_seqlens_k=cu.clone(), max_seqlen_k=64)
    attention(q, q, q, **kw, scale=-0.1)
    assert calls == [0, 0, 'triton', 'triton']


@cuda
@pytest.mark.parametrize("hk,d", [(8,64), (2,64), (8,128), (2,128)])
@pytest.mark.parametrize("causal", [False, True])
def test_cute_default_against_independent_packs(hk, d, causal):
    lengths = (33, 0, 127, 65)
    case = Case(True, lengths, lengths, 8, hk, d, causal)
    inputs, dy, kw = input_data(case, 791)
    cu = kw["cu_seqlens_q"]
    shared = dict(cu_seqlens_q=cu, max_seqlen_q=127, causal=causal)
    separate = dict(shared, cu_seqlens_k=cu.clone(), max_seqlen_k=127)
    _check(_run(attention, inputs, dy, shared), _run(attention, inputs, dy, separate), (.003,) * 4)


@cuda
@pytest.mark.parametrize("slots,h,hk,d,cross", [
    (65,8,8,64,False), (100,16,16,64,False), (128,8,2,128,True),
    (256,4,2,64,True), (256,8,8,128,False),
])
def test_many_slots(slots,h,hk,d,cross):
    # Put real work at both sides of slot 64 and in the final slot.
    q = [0]*slots
    q[1:6] = [1,31,32,33,127]
    q[62:65] = [128,129,63]
    q[-1] = 513
    k = list(reversed(q)) if cross else q
    if cross:
        k[-1] = 511
    case = Case(True, tuple(q), tuple(k), h, hk, d, False)
    leaves, dy, kw = input_data(case, 816)
    got = _run(attention, leaves, dy, kw)
    _check(got, oracle(case, leaves, dy), (.08,.12,.12,.12))


def test_slot_limits_and_indexing():
    from rtx._qk_mxfp8_schedule import supports_cute, supports_panels
    assert supports_cute(8,8,64,256,8192,65536)
    assert not supports_cute(8,8,64,257,512,65536)
    assert not supports_cute(32,8,128,256,8192,2**19)
    assert not supports_panels(8,8,64,65,512,8192)
