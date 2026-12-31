"""Sliding windows on packed/native MXFP8 paths, including the quantized adjoint."""
from itertools import accumulate

import pytest
import torch
from torch.nn import functional as F

import rtx

gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                         reason="requires SM120")


def test_window_contract():
    q = torch.empty(128, 8, 64, device="meta", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.empty(3, device="meta", dtype=torch.int32)
    kw = dict(cu_seqlens_q=cu, max_seqlen_q=80)
    for bad in (1, (-2, 3), (0,), (True, 0), (1.5, -1), (0, 2**30)):
        with pytest.raises(ValueError, match="window_size"):
            rtx.mxfp8_flash_attention(q, q, q, **kw, window_size=bad)
    with pytest.raises(ValueError, match="standard"):
        rtx.mxfp8_flash_attention(q, q, q, **kw, window_size=(16, 4), scale=.2)
    with pytest.raises(ValueError, match="window_size"):
        rtx.flash_attention(q[None], q[None], q[None], window_size=(16, 4))
    y = rtx.mxfp8_flash_attention(q, q, q, **kw, window_size=(16, 4))
    assert torch.autograd.grad(y.sum(), q)[0].shape == q.shape


def _offsets(lengths):
    return torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)


def _inputs(a, b, d, hk):
    q, k, v = [torch.randn(n, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for n, h in ((sum(a), 8), (sum(b), hk), (sum(b), hk))]
    cu = _offsets(a)
    return (q, k, v), dict(cu_seqlens_q=cu, max_seqlen_q=max(a), cu_seqlens_k=cu if a == b else _offsets(b),
                          max_seqlen_k=max(b))


def _square(x):
    # Dense reference in [H,M,N]. Every sequence starts a new scale grid.
    h, m, n = x.shape
    t = F.pad(x, (0, -n % 32, 0, -m % 32))
    tiles = t.view(h, t.size(1) // 32, 32, t.size(2) // 32, 32)
    peak = tiles.abs().amax((2, 4), keepdim=True)
    scale = (peak.clamp_min(1e-20) / 448).log2().ceil().exp2()
    return ((tiles / scale).to(torch.float8_e4m3fn).float() * scale).view_as(t)[:, :m, :n]


def _reference(q, k, v, dy, window, causal):
    nq, h, d = q.shape
    nk, hk, _ = k.shape
    if not nq or not nk:
        return tuple(torch.zeros_like(t) for t in (q, q, k, v))
    q, k, v, dy = (_square(t.transpose(0, 1).float()).repeat_interleave(h // t.size(1), 0)
                   for t in (q, k, v, dy))
    left, right = window
    if causal:
        right = 0
    dist = torch.arange(nk, device=q.device)[None, :] - torch.arange(nq, device=q.device)[:, None] + nq - nk
    mask = (dist >= (-left if left >= 0 else -nk-nq)) & (dist <= (right if right >= 0 else nk+nq))
    score = (q @ k.mT * d**-.5).masked_fill(~mask, -torch.inf)
    # Emulate the online PV operand at each 64-key step. dV uses the final P.
    peak = torch.full_like(score[..., :1], -torch.inf)
    total = torch.zeros_like(peak)
    acc = torch.zeros_like(q)

    def fp8(x):
        return (x * 256).to(torch.float8_e4m3fn).float() / 256

    for block, value in zip(score.split(64, 2), v.split(64, 1), strict=True):
        hi = torch.maximum(peak, block.amax(-1, keepdim=True))
        center = torch.where(hi.isfinite(), hi, 0)
        corr = (peak - center).exp()
        numerator = (block - center).exp()
        acc = acc * corr + fp8(numerator) @ value
        total = total * corr + numerator.sum(-1, keepdim=True)
        peak = hi
    out = (acc / total.clamp_min(1)).bfloat16().float()
    p = (score - torch.where(peak.isfinite(), peak, 0)).exp() / total.clamp_min(1)
    ds = _square(p * (dy @ v.mT - (dy * out).sum(-1, keepdim=True)))

    def reduce(x):
        return x.unflatten(0, (hk, h // hk)).sum(1)

    return tuple(x.transpose(0, 1).bfloat16() for x in
                 (out, ds @ k * d**-.5, reduce(ds.mT @ q) * d**-.5, reduce(fp8(p).mT @ dy)))


def _close(x, y, tol=.003):
    assert torch.isfinite(x).all()
    assert (x.float() - y.float()).norm() < tol * y.float().norm().clamp_min(.1)


@gpu
@pytest.mark.parametrize("d,hk,window,causal,a,b", [
    (64, 8, (127, 72), False, [97, 0, 389], [97, 0, 389]),
    (64, 2, (63, -1), True, [512], [512]),
    (128, 2, (131, 33), False, [97, 0, 130, 320], [11, 65, 0, 512]),
    (128, 8, (-1, 17), False, [19, 279], [192, 129]),
    (64, 8, (63, -1), False, [298, 32, 0], [19, 127, 23]),
    (64, 8, (0, 0), False, [257], [257]),
])
def test_packed_adjoint(d, hk, window, causal, a, b):
    torch.manual_seed(97)
    xs, kw = _inputs(a, b, d, hk)
    kw.update(window_size=window, causal=causal)
    y = rtx.mxfp8_flash_attention(*xs, **kw)
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, xs, dy)
    with torch.no_grad():
        parts = zip(xs[0].split(a), xs[1].split(b), xs[2].split(b), dy.split(a), strict=True)
        expected = [_reference(*part, window, causal) for part in parts]
        out, *refs = [torch.cat(group) for group in zip(*expected, strict=True)]
        _close(y, out)
        for grad, ref in zip(grads, refs, strict=True):
            _close(grad, ref, .008)
        _close(rtx.flash_attention(*xs, inference_precision="mxfp8", **kw), out, .012)
        assert y[out.eq(0).all(-1)].count_nonzero() == 0


@gpu
def test_window_graph_replay():
    torch.manual_seed(77)
    xs, kw = _inputs([256, 128], [256, 128], 64, 2)
    kw.update(window_size=(63, 13))
    dy = torch.randn_like(xs[0])

    def step(*inputs):
        y = rtx.mxfp8_flash_attention(*inputs, **kw)
        return y.detach(), *torch.autograd.grad(y, inputs, dy)

    with torch.cuda.stream(torch.cuda.Stream()):
        step(*xs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = step(*xs)
        kw["cu_seqlens_q"].copy_(_offsets([160, 224]))
        with torch.no_grad():
            xs[0].normal_()
        graph.replay()
        for actual, ref in zip(captured, step(*xs), strict=True):
            _close(actual, ref)


@gpu
@pytest.mark.parametrize("provider_name", ["RTX_MXFP8", "RTX_MXFP8_CUTE"])
@torch.inference_mode()
def test_window_provider(provider_name):
    from torch.nn.attention.varlen import AuxRequest, varlen_attn, varlen_attn_out
    from tests.test_torch_attention import provider

    torch.manual_seed(332)
    xs, kw = _inputs([97, 161], [97, 161], 64, 2)
    cu = kw["cu_seqlens_q"]
    opts = dict(window_size=(19, 7), enable_gqa=True, return_aux=AuxRequest(lse=True))
    with provider(provider_name):
        out, lse = varlen_attn(*xs, cu, cu, 161, 161, **opts)
        dest = torch.empty_like(out)
        _, aux = varlen_attn_out(dest, *xs, cu, cu, 161, 161, **opts)
    ref = rtx.flash_attention(*xs, **kw, inference_precision="mxfp8", window_size=(19, 7))
    assert torch.equal(out, ref) and torch.equal(dest, ref) and torch.equal(lse, aux)
    # Inference Q/K use independent 32-channel row scales.
    def quant(x):
        x = x.float().unflatten(-1, (-1, 32))
        scale = (x.abs().amax(-1, keepdim=True) / 448).log2().ceil().exp2()
        return ((x / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2).transpose(0, 1)
    expected = []
    for q, k in zip(*(x.split([97, 161]) for x in xs[:2]), strict=True):
        indices = torch.arange(len(q), device="cuda")
        dist = indices[None, :] - indices[:, None]
        score = quant(q) @ quant(k).repeat_interleave(4, 0).mT / 8
        expected.append(score.masked_fill((dist < -19) | (dist > 7), -torch.inf).logsumexp(-1))
    torch.testing.assert_close(lse, torch.cat(expected, -1), atol=2e-5, rtol=1e-5)


@gpu
def test_window_tuning_and_compile(tmp_path):
    from rtx.autotune import tune_flash_attention, tune_mxfp8_flash_attention
    from rtx.autotune.effort import AutotunePolicy

    torch.manual_seed(315)
    xs, kw = _inputs([97, 161], [97, 161], 64, 2)
    kw.update(window_size=(31, 0))
    tune = dict(workload_samples=[[97, 161], [129, 129]], autotune_cache_dir=tmp_path,
                tuning_policy=AutotunePolicy(max_trials=4, max_seconds=60))
    plan = tune_mxfp8_flash_attention(*xs, **kw, **tune)
    assert plan == tune_mxfp8_flash_attention(*xs, **kw, **tune, cache_only=True)
    assert plan.schedule[1] and plan.schedule[3]
    with pytest.raises(ValueError, match="plan"):
        rtx.mxfp8_flash_attention(*xs, **dict(kw, window_size=(32, 0)), plan=plan)
    compiled = torch.compile(rtx.mxfp8_flash_attention, fullgraph=True, dynamic=False)
    dy = torch.randn_like(xs[0])
    for lens in ([97, 161], [129, 129]):
        kw["cu_seqlens_q"].copy_(_offsets(lens))
        expected = rtx.mxfp8_flash_attention(*xs, **kw)
        y = compiled(*xs, **kw, plan=plan)
        _close(y, expected)
        for x, ref in zip(torch.autograd.grad(y, xs, dy), torch.autograd.grad(expected, xs, dy), strict=True):
            _close(x, ref)
    with torch.no_grad():
        kw.update(inference_precision="mxfp8")
        plan = tune_flash_attention(*xs, **kw, **tune)
        assert plan == tune_flash_attention(*xs, **kw, **tune, cache_only=True)
        with pytest.raises(ValueError, match="plan"):
            rtx.flash_attention(*xs, **dict(kw, window_size=(0, 0)), plan=plan)
        _close(rtx.flash_attention(*xs, **kw, plan=plan), rtx.flash_attention(*xs, **kw))


@gpu
@pytest.mark.parametrize("storage", ["bf16", "mxfp8"])
def test_window_layer_and_rolling_decode(storage):
    from tests.test_mxfp8_inference import _unpack

    torch.manual_seed(309)
    layer = rtx.MXFP8Attention(512, device="cuda", num_kv_heads=2, causal=True,
                               config=rtx.MXFP8AttentionConfig(window_size=(4, 0), output_storage=storage))
    x = torch.randn(2, 71, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(2, 71, 32, device="cuda")
    y = layer(x.flatten(0, 1), sin=angles.sin().flatten(0, 1), cos=angles.cos().flatten(0, 1),
              cu_seqlens=_offsets([71, 71]), max_seqlen=71)
    grads = torch.autograd.grad(y, (x, *layer.parameters()), torch.randn_like(y))
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    p = layer.eval().prepare_inference()
    out, cache = p.prefill(x, sin=angles.sin(), cos=angles.cos(), capacity=5)
    _close(out.flatten(0, 1), y, .005)
    assert cache.kv[0].size(1) == 5
    history = [t.clone() for t in cache.kv]
    for i in range(11):
        token = torch.randn(2, 512, dtype=x.dtype, device=x.device)
        phase = torch.randn(2, 32, device=x.device)
        sin, cos = phase.sin(), phase.cos()
        actual = p.decode(token, cache, sin=sin, cos=cos)
        assert cache.length == 72 + i
        q, kv = p._self(token, sin, cos, cache.cu, 1)
        history = [torch.cat((t[:, 1:], row[:, None]), 1) for t, row in zip(history, kv, strict=True)]
        k, v = (_unpack(*pair).repeat_interleave(4, 2) for pair in (history[:2], history[2:]))
        prob = ((_unpack(*q)[:, None] * k).sum(-1) / 8).softmax(1)
        value = (prob[..., None] * v).sum(1).flatten(1)
        if storage == "bf16":
            _close(actual, layer.out_proj(value.bfloat16()), .003)
        else:
            _close(actual, value @ _unpack(p._out, p._scales).T, .04)


@gpu
def test_projected_cross_window(tmp_path):
    from rtx.autotune.effort import AutotunePolicy

    torch.manual_seed(308)
    layer = rtx.MXFP8Attention(512, num_kv_heads=2, device="cuda", autotune="balanced", rope=False,
                               autotune_cache_dir=tmp_path, tuning_policy=AutotunePolicy(max_trials=5, max_seconds=60),
                               config=rtx.MXFP8AttentionConfig(window_size=(32, 7)))
    x, m = [torch.randn(n, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True) for n in (171, 135)]
    query = dict(cu_seqlens=_offsets([35, 136]), max_seqlen=136)
    memory = dict(cu_seqlens=_offsets([78, 57]), max_seqlen=78)
    kw = dict(**query, **{k + "_k": v for k, v in memory.items()})
    layer.autotune_(x, m, **kw, workload_samples=[([35, 136], [78, 57])])
    y = torch.compile(layer, fullgraph=True, dynamic=False)(x, m, **kw)
    grads = torch.autograd.grad(y, (x, m, *layer.parameters()), torch.randn_like(y))
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    assert not y[35:107].count_nonzero() and not grads[0][35:107].count_nonzero()
    p = layer.eval().prepare_inference()
    _close(p(x, p.prepare_memory(m, **memory), **query), y, .01)


@gpu
@torch.inference_mode()
def test_dense_asymmetric_inference():
    torch.manual_seed(413)
    xs, kw = _inputs([131, 131], [77, 77], 64, 2)
    opts = dict(window_size=(20, 13), inference_precision="mxfp8", scale=.15)
    ref = rtx.flash_attention(*xs, **kw, **opts)
    dense = rtx.flash_attention(*(t.view(2, -1, *t.shape[1:]) for t in xs), **opts)
    assert torch.equal(dense.flatten(0, 1), ref)
    assert not dense[:, :41].count_nonzero()


@gpu
@pytest.mark.parametrize("d", [64, 128])
def test_grouped_window_backward(d):
    # Exercise the large-grid seed (grouped-head dK/dV) against a CTA per
    # query head, including a partial last KV tile and an empty sequence.
    from rtx import _mxfp8_cute as mx

    torch.manual_seed(206)
    lengths = [0, 511, 79, 257] * 4
    xs, opts = _inputs(lengths, lengths, d, 2)
    cu = opts["cu_seqlens_q"]
    window = (255, 0)
    y = rtx.mxfp8_flash_attention(*xs, cu_seqlens_q=cu, max_seqlen_q=512, window_size=window)
    seed = mx.native_plan(d, False, hq=8, hk=2, batch=16, bound=512, causal=True, window=window)
    assert mx.BWD[seed.backward].group > 1
    ref = mx.attention(*xs, cu, 512, plan=seed._replace(backward=8 if d == 64 else 9),
                       window=window, causal=True)
    dy = torch.randn_like(y)
    for x, target in zip(torch.autograd.grad(y, xs, dy), torch.autograd.grad(ref, xs, dy), strict=True):
        _close(x, target)
