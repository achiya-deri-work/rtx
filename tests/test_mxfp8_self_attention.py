"""Model-facing packed MXFP8 self-attention, functional call and plan lifetime."""

import itertools

import pytest
import torch
import torch.nn.functional as F

import rtx

cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                          reason="requires SM120")


def test_parameters_and_checkpoint():
    layer = rtx.MXFP8SelfAttention(512, num_kv_heads=2)
    assert not hasattr(rtx, "mxfp8_projected_attention")
    assert set(layer.state_dict()) == {
        "q_proj.weight", "k_proj.weight", "v_proj.weight", "out_proj.weight", "qk_weight", "log_gain"}
    assert layer.k_proj.weight.shape == (128, 512)
    assert layer.qk_weight.shape == (2, 1, 64) and layer.qk_weight.eq(1).all()
    assert layer.log_gain.shape == (8, 1, 1) and layer.log_gain.eq(0).all()
    with torch.no_grad():
        layer.qk_weight.uniform_(.95, 1.05)
        layer.log_gain.uniform_(-.1, .1)
    before = {k: v.clone() for k, v in layer.state_dict().items()}
    layer.bfloat16()
    clone = rtx.MXFP8SelfAttention(512, num_kv_heads=2, device="meta").to_empty(device="cpu")
    clone.load_state_dict(layer.state_dict())
    for name, tensor in clone.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
    bare = rtx.MXFP8SelfAttention(384, head_dim=64, qk_norm=False, learnable_scale=False)
    assert bare.out_proj.weight.shape == (384, 512)
    assert len(list(bare.parameters())) == 4


@pytest.mark.parametrize("kwargs", [
    dict(num_heads=5), dict(num_kv_heads=3), dict(head_dim=32), dict(eps=0),
    dict(autotune="on"), dict(precision="bf16"), dict(dtype=torch.float16), dict(rope=1),
])
def test_reject_architecture(kwargs):
    with pytest.raises((ValueError, TypeError)):
        rtx.MXFP8SelfAttention(512, device="meta", **kwargs)


def test_config_and_metadata():
    for kwargs in (dict(backward_state="residual"), dict(projection_precision="fp16")):
        with pytest.raises(ValueError):
            rtx.MXFP8AttentionConfig(**kwargs)
    layer = rtx.MXFP8SelfAttention(512, device="meta")
    x = torch.empty((64, 512), dtype=torch.bfloat16, device="meta")
    pos = x.new_empty((64, 32), dtype=torch.float32)
    cu = x.new_empty((3,), dtype=torch.int32)
    args = dict(sin=pos, cos=pos, cu_seqlens=cu, max_seqlen=32)
    for change in (dict(sin=None), dict(cos=pos[:, :16]), dict(sin=pos.bfloat16()),
                   dict(max_seqlen=31), dict(max_seqlen=8193), dict(cu_seqlens=cu.long())):
        with pytest.raises(ValueError):
            layer(x, **(args | change))
    with pytest.raises(ValueError, match="CUDA"):
        layer(x, **args)
    with pytest.raises(ValueError, match="BF16"):
        layer(x.float(), **args)
    with pytest.raises(ValueError, match="projection"):
        layer(x[:, :-1], **args)


def _case(hk=8, d=64, causal=False, state="output", **options):
    torch.manual_seed(419)
    layer = rtx.MXFP8SelfAttention(512, num_kv_heads=hk, head_dim=d, causal=causal,
                                   config=rtx.MXFP8AttentionConfig(backward_state=state),
                                   device="cuda", **options)
    with torch.no_grad():
        if layer.log_gain is not None:
            layer.log_gain.uniform_(-.2, .2)
        if layer.qk_weight is not None:
            layer.qk_weight.uniform_(.8, 1.2)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 0, 31, 128, 256], device="cuda", dtype=torch.int32)
    pos = torch.randn(len(x), d // 2, device="cuda")
    args = dict(cu_seqlens=cu, max_seqlen=128)
    if layer.rope:
        args.update(sin=pos.sin(), cos=pos.cos())
    return layer, x, args


def _functional(m, x, kw):
    return rtx.mxfp8_self_attention(
        x, m.q_proj.weight, m.k_proj.weight, m.v_proj.weight, m.out_proj.weight,
        head_dim=m.head_dim, qk_weight=m.qk_weight, log_gain=m.log_gain,
        eps=m.eps, causal=m.causal, config=m.config, **kw)


def _check(actual, reference, tolerance=.005):
    for a, b in zip(actual, reference, strict=True):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert (a.float() - b.float()).norm() <= tolerance * b.float().norm()


@cuda
@pytest.mark.parametrize("hk,d,causal,state", [
    (8, 64, False, "output"), (8, 128, True, "input"),
    (2, 64, True, "output"), (2, 128, False, "output")])
def test_previous_composition_and_saved_storage(hk, d, causal, state):
    from rtx._qk_mxfp8_projected import packed_projected_attention

    layer, x, kw = _case(hk, d, causal, state)
    prologue = rtx.RMSNormRoPEScale(8, d, initial_scale=1., output_format="mxfp8",
                                     backward_state=state, tuning_policy=False, device="cuda")
    prologue.rmsnorm_weight, prologue.scales = layer.qk_weight, layer.log_gain
    leaves = (x, *layer.parameters())
    dy = torch.randn_like(x)
    def previous():
        q, k, v = (proj(x).view(len(x), -1, d) for proj in (layer.q_proj, layer.k_proj, layer.v_proj))
        return packed_projected_attention(prologue, q, k, v, layer.out_proj.weight, kw["sin"],
                                          kw["cos"], kw["cu_seqlens"], kw["max_seqlen"], causal=causal)
    sizes = []
    for fn in (previous, lambda: layer(x, **kw), lambda: _functional(layer, x, kw)):
        saved = {}
        def record(t):
            storage = t.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return t.detach()
        with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
            y = fn()
        sizes.append(sum(saved.values()))
        result = (y, *torch.autograd.grad(y, leaves, dy))
        if fn is previous:
            ref = result
        else:
            assert torch.equal(y, ref[0])
            _check(result, ref)
    assert sizes[0] == sizes[1] == sizes[2]


@cuda
@pytest.mark.parametrize("norm,rope,gain", list(itertools.product((False, True), repeat=3)))
def test_architecture_against_fp32(norm, rope, gain):
    m, x, kw = _case(2, 64, True, qk_norm=norm, rope=rope, learnable_scale=gain)
    leaves = (x, *m.parameters())
    q, k, v = (F.linear(x.float(), proj.weight.float()).view(len(x), -1, 64)
               for proj in (m.q_proj, m.k_proj, m.v_proj))
    if norm:
        q, k = (F.rms_norm(t, (64,), w.flatten(), eps=m.eps) for t, w in zip((q, k), m.qk_weight))
    if rope:
        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            s, c = kw["sin"][:, None], kw["cos"][:, None]
            return torch.cat((a*c-b*s, b*c+a*s), -1)
        q, k = rotate(q), rotate(k)
    if gain:
        q = q * m.log_gain.exp().view(1, 8, 1)
    parts = []
    for start, end in ((0, 31), (31, 128), (128, 256)):
        a, b, c = (t[start:end].transpose(0, 1) for t in (q, k, v))
        scores = a @ b.repeat_interleave(4, 0).mT / 8
        probs = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
        parts.append((probs @ c.repeat_interleave(4, 0)).transpose(0, 1))
    ref = F.linear(torch.cat(parts).flatten(1), m.out_proj.weight.float())
    dy = torch.randn_like(x)
    reference = torch.autograd.grad(ref, leaves, dy.float())
    for projection in (("auto", "combined") if norm else ("auto",)):
        m.config = rtx.MXFP8AttentionConfig(qkv_projection=projection)
        y = m(x, **kw)
        _check([y], [ref], .09)
        _check(torch.autograd.grad(y, leaves, dy), reference, .25)


@cuda
@pytest.mark.parametrize("norm,rope,balanced", [(True, True, True), (False, True, False),
                                                  (False, False, False), (True, False, False)])
def test_compiled_and_warm(tmp_path, norm, rope, balanced):
    m, x, kw = _case(qk_norm=norm, rope=rope, autotune="balanced" if balanced else "off",
                     autotune_cache_dir=tmp_path)
    leaves = (x, *m.parameters())
    if balanced:
        rng = torch.cuda.get_rng_state()
        m.autotune_(x, **kw)
        assert torch.equal(rng, torch.cuda.get_rng_state()) and all(t.grad is None for t in leaves)
        assert len(list(tmp_path.rglob("*.json"))) == 1
    compiled = torch.compile(m, fullgraph=True, dynamic=False)
    for offsets in ([0, 0, 31, 128, 256], [0, 128, 128, 193, 256]):
        kw["cu_seqlens"].copy_(torch.tensor(offsets, dtype=torch.int32))
        dy = torch.randn_like(x)
        with torch.autocast("cuda", dtype=torch.float16):
            y = compiled(x, **kw)
        assert y.dtype == torch.bfloat16
        ref = _functional(m, x, kw)
        _check((y, *torch.autograd.grad(y, leaves, dy)),
               (ref, *torch.autograd.grad(ref, leaves, dy)), .02)
    assert len(m._plans) == int(balanced)


@cuda
def test_balanced_first_hit_reuse_and_inference(tmp_path, monkeypatch):
    from rtx.autotune import self_attention as tuner

    m, x, kw = _case(2, 128, True, autotune="balanced", autotune_cache_dir=tmp_path)
    y = m(x, **kw)
    assert len(m._plans) == 1
    with torch.inference_mode():
        # Training and inference can choose different arithmetic schedules.
        # Reloading the same phase must reproduce its own exact result.
        inference = m(x, **kw)
        torch.testing.assert_close(inference, y.detach(), atol=.005, rtol=.01)
    assert len(m._plans) == 2 and len(list(tmp_path.rglob("*.json"))) == 2
    m2, x2, kw2 = _case(2, 128, True, autotune="balanced", autotune_cache_dir=tmp_path)
    monkeypatch.setattr(tuner, "_measure", lambda *a: pytest.fail("missed disk winner"))
    y2 = m2(x2, **kw2)
    assert torch.equal(y, y2)
    with torch.inference_mode():
        assert torch.equal(m2(x2, **kw2), inference)
    assert m._plans == m2._plans


@cuda
@pytest.mark.parametrize("norm", [True, False])
def test_table_gradients_and_frozen_partial(norm):
    m, x, kw = _case(2, 64, True, "input", qk_norm=norm)
    m.requires_grad_(False)
    kw["sin"].requires_grad_()
    kw["cos"].requires_grad_()
    x = x.detach()
    leaves = (kw["sin"], kw["cos"])
    y = m(x, **kw)
    dy = torch.randn_like(y)
    ref = torch.autograd.grad(y, leaves, dy)
    compiled = torch.compile(m, fullgraph=True, dynamic=False)
    actual = torch.autograd.grad(compiled(x, **kw), leaves, dy)
    _check(actual, ref, .02)


@cuda
def test_capture_replay_offsets_and_two_forwards():
    m, x, kw = _case(2, 64, True)
    leaves = (x, *m.parameters())
    dy = torch.randn_like(x)
    def step():
        y = m(x, **kw)
        return y, *torch.autograd.grad(y, leaves, dy)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = step()
        for offsets in ([0, 0, 31, 128, 256], [0, 128, 128, 193, 256]):
            kw["cu_seqlens"].copy_(torch.tensor(offsets, dtype=torch.int32))
            with torch.no_grad():
                x.normal_()
                dy.normal_()
            graph.replay()
            _check(actual, step())
        first = m(x, **kw)
        second = m(-x, **kw)
        torch.autograd.grad(second, leaves, dy)
        _check((first, *torch.autograd.grad(first, leaves, dy)), step())


@cuda
@pytest.mark.parametrize("hk,d,output", [(8, 64, "bf16"), (2, 128, "mxfp8")])
def test_mxfp8_projection_training(hk, d, output):
    m, x, kw = _case(hk, d, hk == 2)
    m.config = rtx.MXFP8AttentionConfig(projection_precision="mxfp8",
                                        qkv_projection="combined", output_storage=output)
    leaves = (x, *m.parameters())
    dy = torch.randn_like(x)
    eager = m(x, **kw)
    ref = torch.autograd.grad(eager, leaves, dy)
    compiled = torch.compile(m, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    y = compiled(x, **kw)
    _check((y, *torch.autograd.grad(y, leaves, dy)), (eager, *ref))
    m.config = rtx.MXFP8AttentionConfig(qkv_projection="combined", output_storage=output)
    bf = m(x, **kw)
    assert not torch.equal(bf, eager)
    _check((eager,), (bf,), .25)


@cuda
def test_mxfp8_cross_projection_gradients():
    torch.manual_seed(144)
    cfg = rtx.MXFP8AttentionConfig(projection_precision="mxfp8", qkv_projection="combined",
                                    output_storage="mxfp8")
    layer = rtx.MXFP8Attention(512, kv_dim=768, head_dim=64, num_kv_heads=2, device="cuda", config=cfg)
    x = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    memory = torch.randn(512, 768, dtype=x.dtype, device=x.device, requires_grad=True)
    qpos = torch.randn(256, 32, device=x.device)
    kpos = torch.randn(512, 32, device=x.device)
    kw = dict(sin=qpos.sin(), cos=qpos.cos(), sin_k=kpos.sin(), cos_k=kpos.cos(),
              cu_seqlens=torch.tensor([0, 128, 256], dtype=torch.int32, device=x.device),
              cu_seqlens_k=torch.tensor([0, 256, 512], dtype=torch.int32, device=x.device),
              max_seqlen=128, max_seqlen_k=256)
    leaves = (x, memory, *layer.parameters())
    dy = torch.randn_like(x)
    expected = layer(x, memory, **kw)
    grads = torch.autograd.grad(expected, leaves, dy)
    fn = torch.compile(layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    actual = fn(x, memory, **kw)
    _check((actual, *torch.autograd.grad(actual, leaves, dy)), (expected, *grads))
