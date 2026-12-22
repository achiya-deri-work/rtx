"""Frozen projections, reusable packed memory and append-only decode."""
import pytest
import torch
import rtx
from tests.test_mxfp8_self_attention import cuda


def _inputs(lengths, width, d):
    x = torch.randn(sum(lengths), width, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(sum(lengths), d // 2, device="cuda")
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    return x, dict(cu_seqlens=cu, max_seqlen=max(lengths), sin=a.sin(), cos=a.cos())


def _check(actual, expected, tolerance=.003):
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < tolerance, float(error)


@cuda
@pytest.mark.parametrize("storage,d,hk,hq", [("mxfp8", 64, 8, 8), ("bf16", 128, 2, 8),
                                             ("mxfp8_square", 128, 8, 8), ("mxfp8_residual", 64, 2, 8),
                                             ("bf16", 64, 3, 12), ("bf16", 128, 16, 16)])
@torch.no_grad()
def test_frozen_memory(storage, d, hk, hq):
    torch.manual_seed(71)
    layer = rtx.MXFP8Attention(512, num_heads=hq, head_dim=d, num_kv_heads=hk, device="cuda",
                               config=rtx.MXFP8AttentionConfig(output_storage=storage))
    with pytest.raises(ValueError, match="eval"):
        layer.prepare_inference()
    layer.log_gain.normal_(0, .2)
    p = layer.eval().prepare_inference()
    x, kw = _inputs([13, 75, 9], 512, d)
    m, kv = _inputs([67, 11, 129], 512, d)
    cache = p.prepare_memory(m, **kv)
    _check(p(x, **kw), layer(x, **kw))
    cross = {k + "_k": v for k, v in kv.items()}
    expected = layer(x, m, **kw, **cross, residual=x)
    with pytest.raises(ValueError, match="snapshot"):
        layer.prepare_inference()(x, cache, **kw)
    with pytest.raises(ValueError, match="slots"):
        p(x, cache, **_inputs([97], 512, d)[1])
    m.zero_()
    kv["cu_seqlens"].zero_()
    for w in layer.parameters():
        w.zero_()
    _check(p(x, cache, **kw, residual=x), expected)
    if storage == "mxfp8":
        compiled = torch.compile(p, fullgraph=True, dynamic=False)
        _check(compiled(x, cache, **kw, residual=x), expected)


def _unpack(data, scales):
    return data.view(torch.float8_e4m3fn).float() * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)


@cuda
@pytest.mark.parametrize("storage,d,hk,hq", [("bf16", 64, 8, 8), ("bf16", 128, 2, 8),
                                             ("mxfp8", 64, 2, 8), ("mxfp8_residual", 128, 8, 8),
                                             ("mxfp8_square", 128, 2, 8), ("bf16", 64, 1, 4),
                                             ("bf16", 128, 4, 12), ("bf16", 64, 8, 24), ("bf16", 64, 32, 32)])
@torch.no_grad()
def test_decode(storage, d, hk, hq):
    torch.manual_seed(372)
    b, n = 2, 127
    layer = rtx.MXFP8Attention(512, num_heads=hq, head_dim=d, num_kv_heads=hk, causal=True, device="cuda",
                               config=rtx.MXFP8AttentionConfig(output_storage=storage)).eval()
    p = layer.prepare_inference()
    x, kw = _inputs([n] * b, 512, d)
    y, cache = p.prefill(x.view(b, n, -1), capacity=n+3,
                         sin=kw["sin"].view(b, n, -1), cos=kw["cos"].view(b, n, -1))
    _check(y.flatten(0, 1), layer(x, **kw))
    old = [t[:, :n].clone() for t in cache.kv]
    full, s, c = x.view(b, n, -1), kw["sin"].view(b, n, -1), kw["cos"].view(b, n, -1)
    for length in range(n+1, n+4):
        token, pos = _inputs([1] * b, 512, d)
        sin, cos = pos["sin"], pos["cos"]
        out = p.decode(token, cache, sin=sin, cos=cos)
        assert cache.length == length
        q, _ = p._self(token, sin, cos, cache.cu, 1)
        q = _unpack(*q)
        k, ks, v, vs = [t[:, :length] for t in cache.kv]
        k = _unpack(k, ks).repeat_interleave(hq // hk, 2)
        v = _unpack(v, vs).repeat_interleave(hq // hk, 2)
        prob = ((q[:, None] * k).sum(-1) / d**.5).softmax(1)
        o = (prob[..., None] * v).sum(1)
        if storage == "bf16":
            _check(out, layer.out_proj(o.bfloat16().flatten(1)), .002)
        else:
            w = layer.out_proj.weight.float() if p._scales is None else _unpack(p._out, p._scales)
            _check(out, o.flatten(1) @ w.T, .04 if p._scales is not None else .005)
        full, s, c = (torch.cat((a, z[:, None]), 1) for a, z in ((full, token), (s, sin), (c, cos)))
        cu = cache.cu * length
        prefix = layer(full.flatten(0, 1), cu_seqlens=cu, max_seqlen=length,
                       sin=s.flatten(0, 1), cos=c.flatten(0, 1))
        _check(out, prefix.view(b, length, -1)[:, -1], .125)
    for t, original in zip(cache.kv, old):
        assert torch.equal(t[:, :n], original)
    with pytest.raises(ValueError, match="capacity"):
        p.decode(token, cache, sin=sin, cos=cos)
    with pytest.raises(ValueError, match="snapshot"):
        layer.prepare_inference().decode(token, cache, sin=sin, cos=cos)


@cuda
@pytest.mark.parametrize("rope,norm", [(True, False), (False, False), (False, True)])
@torch.no_grad()
def test_unequal_width_and_optional_transforms(rope, norm):
    torch.manual_seed(56)
    layer = rtx.MXFP8Attention(512, head_dim=64, kv_dim=384, device="cuda", rope=rope,
                               causal=True, qk_norm=norm, learnable_scale=False,
                               config=rtx.MXFP8AttentionConfig(qkv_projection="separate")).eval()
    x, q = _inputs([32, 0, 3], 512, 64)
    m, k = _inputs([0, 12, 30], 384, 64)
    if not rope:
        for kw in (q, k):
            del kw["sin"], kw["cos"]
    p = layer.prepare_inference()
    cache = p.prepare_memory(m, **k)
    with pytest.raises(ValueError, match="memory"):
        p(x, **q)
    expected = layer(x, m, **q, **{name+"_k": t for name, t in k.items()})
    _check(p(x, cache, **q), expected)


@cuda
def test_single_token_inference_mode():
    layer = rtx.MXFP8Attention(512, device="cuda", causal=True, rope=False).eval()
    with torch.inference_mode():
        p = layer.prepare_inference()
        x = torch.randn(1, 1, 512, device="cuda", dtype=torch.bfloat16)
        _, cache = p.prefill(x, capacity=2)
    y = p.decode(x[:, 0], cache)
    assert y.isfinite().all() and not y.requires_grad


@cuda
def test_inference_operators():
    from rtx.kernels.qk_mxfp8_decode import cached_decode
    from rtx.kernels.qk_mxfp8_output import prepacked_output_linear

    layer = rtx.MXFP8Attention(512, device="cuda", causal=True, num_kv_heads=2,
                               config=rtx.MXFP8AttentionConfig(output_storage="mxfp8")).eval()
    p = layer.prepare_inference()
    x, kw = _inputs([129, 129], 512, 64)
    _, cache = p.prefill(x.view(2, 129, 512), capacity=129,
                         sin=kw["sin"].view(2, 129, 32), cos=kw["cos"].view(2, 129, 32))
    q, _ = p._self(x[:2], kw["sin"][:2], kw["cos"][:2], cache.cu, 1)
    args = (*q, *cache.kv, 129, "mxfp8")
    torch.library.opcheck(cached_decode, args)
    o, scales = cached_decode(*args)
    torch.library.opcheck(prepacked_output_linear, (o, scales, p._out, p._scales, x[:2]))


@cuda
@torch.no_grad()
def test_prepared_mxfp8_projection():
    torch.manual_seed(131)
    config = rtx.MXFP8AttentionConfig(projection_precision="mxfp8", qkv_projection="combined",
                                       output_storage="mxfp8")
    layer = rtx.MXFP8Attention(512, device="cuda", config=config).eval()
    prepared = layer.prepare_inference()
    x, kw = _inputs([128, 128], 512, 64)
    m, kv = _inputs([256, 256], 512, 64)
    memory = prepared.prepare_memory(m, **kv)
    _check(prepared(x, **kw), layer(x, **kw))
    _check(prepared(x, memory, **kw), layer(x, m, **kw, **{k + "_k": v for k, v in kv.items()}))
