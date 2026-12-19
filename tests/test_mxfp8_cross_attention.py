"""Independent packed streams, panel legality, replay and projected attention parity."""
from dataclasses import replace
from itertools import accumulate
import json
import math

import pytest
import torch
from torch.nn import functional as F

import rtx
from rtx._qk_mxfp8_schedule import PANELS, PLANS, candidates
from rtx.self_attention import _run
from tests.test_mxfp8_self_attention import _case, _check, cuda


def test_cross_shapes_and_scratch():
    layer = rtx.MXFP8CrossAttention(512, kv_dim=384, num_kv_heads=2, device="meta")
    assert layer.k_proj.weight.shape == layer.v_proj.weight.shape == (128, 384)
    assert layer.q_proj.weight.shape == layer.out_proj.weight.shape == (512, 512)
    with pytest.raises(ValueError, match="kv_dim"):
        rtx.MXFP8CrossAttention(512, kv_dim=0, device="meta")
    args = (256, 4, 64, 64, 2, False, True)
    def plans(budget):
        return [PLANS[i] for i in candidates(*args, budget, kv_extent=(1023, 256), native_dw=True)]
    assert not any(p.offsets for p in plans(0))
    assert any(p.restore_o for p in plans(2*256*512))
    assert not any(p.partial_kv for p in plans(8*1024*6*64-1))
    assert any(p.partial_kv for p in plans(8*1024*6*64))


def _offsets(lengths):
    return torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda")


def _cross(qs, ks, d=64, hk=8, causal=False, **kwargs):
    torch.manual_seed(998)
    m = rtx.MXFP8CrossAttention(512, kv_dim=384, head_dim=d, num_kv_heads=hk, causal=causal,
                                device="cuda", **kwargs)
    with torch.no_grad():
        if m.log_gain is not None:
            m.log_gain.uniform_(-.2, .2)
        if m.qk_weight is not None:
            m.qk_weight.uniform_(.8, 1.2)
    kw = {}
    for suffix, lengths in (("q", qs), ("k", ks)):
        kw["cu_seqlens_"+suffix] = _offsets(lengths)
        kw["max_seqlen_"+suffix] = max(lengths)
        if m.rope:
            pos = torch.randn(sum(lengths), d//2, device="cuda")
            kw["sin_"+suffix], kw["cos_"+suffix] = pos.sin(), pos.cos()
    x, memory = (torch.randn(sum(lengths), width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                 for lengths, width in ((qs, 512), (ks, 384)))
    return m, x, memory, kw


def _reference(m, x, memory, kw, qs, ks):
    def project(layer, x):
        return F.linear(x.float(), layer.weight.float()).unflatten(-1, (-1, m.head_dim))

    def rotate(x, side, index):
        if m.qk_norm:
            x = F.rms_norm(x, (m.head_dim,), m.qk_weight[index, 0], m.eps)
        if m.rope:
            lo, hi = x.chunk(2, -1)
            c, s = kw["cos_"+side][:, None], kw["sin_"+side][:, None]
            x = torch.cat((lo*c - hi*s, hi*c + lo*s), -1)
        return x

    q = rotate(project(m.q_proj, x), "q", 0)
    if m.learnable_scale:
        q = q * m.log_gain.exp().view(1, m.num_heads, 1)
    k = rotate(project(m.k_proj, memory), "k", 1)
    v = project(m.v_proj, memory)
    group = m.num_heads // m.num_kv_heads
    parts = []
    for a, b, c in zip(q.split(qs), k.split(ks), v.split(ks), strict=True):
        if not len(b):
            parts.append(a * 0)
            continue
        scores = (a.transpose(0, 1) @ b.repeat_interleave(group, 1).permute(1, 2, 0)) / math.sqrt(m.head_dim)
        if m.causal:
            mask = scores.new_ones(len(a), len(b), dtype=torch.bool).tril(len(b) - len(a))
            scores = scores.masked_fill(~mask, -torch.inf)
            scores = torch.where(mask.any(-1, keepdim=True), scores, 0.)
            p = scores.softmax(-1) * mask
        else:
            p = scores.softmax(-1)
        parts.append((p @ c.repeat_interleave(group, 1).transpose(0, 1)).transpose(0, 1))
    return F.linear(torch.cat(parts).flatten(1), m.out_proj.weight.float())


@cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d,hk", [(64, 8), (64, 2), (128, 8), (128, 2)])
def test_dense_cross_reference(d, hk, causal):
    qs, ks = [0, 63, 129, 1, 71, 34], [17, 0, 33, 128, 193, 11]
    m, x, memory, kw = _cross(qs, ks, d, hk, causal)
    leaves = (x, memory, *m.parameters())
    dy = torch.randn_like(x)
    y = m(x, memory, **kw)
    ref = _reference(m, x, memory, kw, qs, ks)
    actual = (y, *torch.autograd.grad(y, leaves, dy))
    expected = (ref, *torch.autograd.grad(ref, leaves, dy.float()))
    assert not y[:63 + (96 if causal else 0)].count_nonzero()
    assert not actual[2][:17].count_nonzero()
    for a, b, tol in zip(actual, expected, (.10, .14, .14, .20, .30, .14, .14, .14, .14), strict=True):
        _check((a,), (b,), tol)


@cuda
@pytest.mark.parametrize("storage,hk,d,causal", [
    ("bf16", 8, 64, False), ("mxfp8_residual", 2, 128, True), ("mxfp8", 8, 128, False),
    ("mxfp8", 2, 64, True)])
def test_tied_self_equivalence(storage, hk, d, causal):
    sa, x, kw = _case(hk, d, causal)
    sa.config = replace(sa.config, output_storage=storage)
    m = rtx.MXFP8CrossAttention(512, num_kv_heads=hk, head_dim=d, causal=causal, device="cuda",
                                 config=sa.config)
    m.load_state_dict(sa.state_dict())
    memory, dy = x.detach().clone().requires_grad_(), torch.randn_like(x)
    cross = {k+"_"+side: v for k, v in kw.items() for side in ("q", "k")}
    ref = sa(x, **kw)
    expected = (ref, *torch.autograd.grad(ref, (x, *sa.parameters()), dy))
    for projection in ("separate", "combined"):
        m.config = replace(m.config, qkv_projection=projection)
        y = m(x, memory, **cross)
        dx, dm, *dw = torch.autograd.grad(y, (x, memory, *m.parameters()), dy)
        _check((y, dx.float()+dm.float(), *dw), expected, .008)


@cuda
@pytest.mark.parametrize("hk,d,causal,storage", [
    (8, 64, False, "mxfp8"), (2, 128, True, "mxfp8_residual"),
    (2, 64, False, "bf16"), (8, 128, True, "bf16")])
def test_plans_independent_offsets_and_combined_kv(hk, d, causal, storage):
    # Q alone meets the old uniform proof. KV is both longer and ragged.
    m, x, memory, kw = _cross([64]*4, [0, 11, 129, 254], d, hk, causal)
    m.config = replace(m.config, output_storage=storage)
    args = m._arguments(x, memory, **kw)
    dy = torch.randn_like(x)
    leaves = (x, memory, *m.parameters())

    def run(plan):
        y = _run(*args, PANELS, plan, residual=x)
        return y, *torch.autograd.grad(y, leaves, dy)

    ref = run(0)
    for plan in candidates(len(x), 4, 64, d, hk, causal, True, 1 << 25,
                           kv_extent=(len(memory), 254), combined=True, native_dw=storage == "mxfp8"):
        _check(run(plan), ref)


@cuda
def test_dispatch_and_validation():
    from rtx._qk_mxfp8_encoder import _kv_backward

    m, x, mem, kw = _cross([91, 8], [64, 17])
    m.config = replace(m.config, qkv_projection="combined", output_storage="mxfp8")
    y = m(x, mem, **kw)
    state = tuple(t.detach() for t in y.grad_fn.saved_tensors)
    args = (torch.randn_like(y), *state[:-1], 64, 91, False, 0, state[-1])
    torch.library.opcheck(_kv_backward, args)
    with pytest.raises(ValueError, match="slots"):
        m(x, mem, **dict(kw, cu_seqlens_k=kw["cu_seqlens_k"][:-1]))
    with pytest.raises(ValueError, match="compact"):
        m(x, mem, **dict(kw, cos_k=kw["cos_q"]))
    with pytest.raises(ValueError, match="max_seqlen"):
        m(x, mem, **dict(kw, max_seqlen_k=1))
    with pytest.raises(ValueError, match="residual"):
        m(x, mem, **kw, residual=mem)


@cuda
@pytest.mark.parametrize("normalize,rope", [(True, True), (False, True), (False, False)])
def test_functional_and_table_gradients(normalize, rope):
    m, x, mem, kw = _cross([3, 13, 115], [39, 90, 1], qk_norm=normalize, rope=rope,
                            config=rtx.MXFP8AttentionConfig(backward_state="input"))
    tables = tuple(v.requires_grad_() for k, v in kw.items() if k.startswith(("sin", "cos")))
    leaves = (x, mem, *m.parameters(), *tables)
    dy = torch.randn_like(x)

    def step(y):
        return (y, *torch.autograd.grad(y, leaves, dy))

    actual = step(m(x, mem, **kw))
    other = rtx.mxfp8_cross_attention(
        x, mem, m.q_proj.weight, m.k_proj.weight, m.v_proj.weight, m.out_proj.weight,
        head_dim=m.head_dim, qk_weight=m.qk_weight, log_gain=m.log_gain, config=m.config, **kw)
    _check(step(other), actual)
    ref = _reference(m, x, mem, kw, [3, 13, 115], [39, 90, 1])
    _check(actual, step(ref), .24)


@cuda
def test_paired_tuning_and_reload(tmp_path, monkeypatch):
    from rtx.autotune import self_attention as tuner

    policy = rtx.AutotunePolicy.preset("quick", max_trials=3, calls_per_sample=1)
    opts = dict(autotune_cache_dir=tmp_path, tuning_policy=policy)
    qs, ks = [127, 31], [32, 191]
    m, x, mem, kw = _cross(qs, ks, autotune="balanced", **opts)
    a, b = [qs, ks], [[30, 126], [48, 166]]
    kw.update(checkpoint_norm=torch.nn.RMSNorm(512, device="cuda"),
              checkpoint_norm_kv=torch.nn.LayerNorm(384, device="cuda"), residual=x)
    with pytest.raises(ValueError):
        m.autotune_(x, mem, **kw, workload_samples=[[qs, [0, 192]]])
    m.autotune_(x, mem, **kw, workload_samples=[a, b, a])
    assert all(t.grad is None for t in (x, mem, *m.parameters()))
    record = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert record["family"] == "mxfp8_cross_attention"
    assert record["config"]["profile"] == [a, b, a]
    assert record["metadata"]["trials"]
    for rows in record["metadata"]["trials"].values():
        assert [row["weight"] for row in rows] == [2, 1]
    monkeypatch.setattr(tuner, "_measure", lambda *a: pytest.fail("unexpected search"))
    cached, *_ = _cross(qs, ks, autotune="cache", **opts)
    cached.autotune_(x, mem, **kw)
    assert m._plans == cached._plans
    cached(x, mem, **dict(kw, max_seqlen_k=400))
    assert len(cached._plans) == 2
    m(x, mem, **kw).sum().backward()
    assert all(t.grad.isfinite().all() for t in (x, mem, *m.parameters(), kw["checkpoint_norm"].weight,
                                                kw["checkpoint_norm_kv"].weight))


@cuda
@pytest.mark.parametrize("projection", ["combined", "separate"])
def test_fullgraph_replay(projection, tmp_path):
    m, x, mem, kw = _cross([43, 88, 0], [0, 45, 120], hk=2, causal=True,
                            config=rtx.MXFP8AttentionConfig(qkv_projection=projection, output_storage="mxfp8"),
                            autotune="cache", autotune_cache_dir=tmp_path)
    m.autotune_(x, mem, **kw)
    dy = torch.randn_like(x)
    compiled = torch.compile(m, fullgraph=True, dynamic=False)

    def step(fn):
        y = fn(x, mem, **kw)
        return y, *torch.autograd.grad(y, (x, mem, *m.parameters()), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _check(step(compiled), step(m))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values = step(compiled)
        kw["cu_seqlens_q"].copy_(_offsets([57, 1, 73]))
        kw["cu_seqlens_k"].copy_(_offsets([120, 45, 0]))
        graph.replay()
        _check(values, step(m))
    torch.cuda.current_stream().wait_stream(stream)


@cuda
def test_outstanding_forwards_and_unequal_long_bounds():
    # Loose KV bound permits local_dkv, but a full query does not prove a
    # uniform KV stride. The two packs have the same total token count.
    m, x, mem, kw = _cross([64]*4, [128, 0, 1, 127])
    kw["max_seqlen_k"] = 4096
    args = m._arguments(x, mem, **kw)
    dy = torch.randn_like(x)
    leaves = (x, mem, *m.parameters())
    ref = m(x, mem, **kw)
    expected = (ref, *torch.autograd.grad(ref, leaves, dy))
    plans = candidates(256, 4, 64, 64, 8, False, True, combined=True, kv_extent=(256, 4096))
    local = next(i for i in plans if PLANS[i].local_dkv)
    combined = next(i for i in plans if PLANS[i].combined)
    a = _run(*args, PANELS, local)
    b = _run(*args, PANELS, combined)
    m(x, mem, **kw)  # skipped backward
    for y in (b, a):
        _check((y, *torch.autograd.grad(y, leaves, dy)), expected)


@cuda
def test_cross_smaller_memory_no_rope_and_no_gain():
    m, x, mem, kw = _cross([127, 129], [7, 14], learnable_scale=False, rope=False)
    dy = torch.randn_like(x)
    leaves = (x, mem, *m.parameters())
    def step():
        y = m(x, mem, **kw)
        return (y, *torch.autograd.grad(y, leaves, dy))

    ref = step()
    m.config = replace(m.config, qkv_projection="combined")
    _check(step(), ref)


@cuda
def test_repeated_gqa128_calibration_with_live_replay(tmp_path):
    """A subsequent cold calibration must not invalidate a retained training graph."""
    from rtx.autotune.attention_plans import _capture

    policy = rtx.AutotunePolicy.preset("quick", max_trials=3, calls_per_sample=1)
    m, x, mem, kw = _cross([65, 63, 0, 64], [128, 0, 95, 33], d=128, hk=2, causal=True,
                           config=rtx.MXFP8AttentionConfig(output_storage="mxfp8"),
                           autotune="balanced", tuning_policy=policy, autotune_cache_dir=tmp_path)
    kw.update(max_seqlen_q=128)
    m.autotune_(x, mem, **kw)
    dy = torch.randn_like(x)

    def run(_):
        y = m(x, mem, **kw)
        return y.detach(), *torch.autograd.grad(y, (x, mem, *m.parameters()), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph, result = _capture(run, 0, 2)
        try:
            for i in range(3):
                other, q, k, opts = _cross([32, 65], [95, 33], d=128, hk=2, causal=True,
                                           autotune="balanced", tuning_policy=policy,
                                           autotune_cache_dir=tmp_path/str(i))
                other.autotune_(q, k, **opts)
                kw["cu_seqlens_q"].copy_(_offsets([33+i, 0, 95-i, 64]))
                kw["cu_seqlens_k"].copy_(_offsets([0, 65, 96+i, 95-i]))
                with torch.no_grad():
                    mem.add_(.01)
                graph.replay()
                _check(result, run(0))
        finally:
            stream.synchronize()
            graph.reset()
    torch.cuda.current_stream().wait_stream(stream)
