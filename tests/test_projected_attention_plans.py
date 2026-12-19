"""Portable projected plans, cache sharing and weighted pack calibration."""
from dataclasses import replace
import json

import pytest
import torch

import rtx
from rtx._qk_mxfp8_schedule import PLANS, candidates
from rtx.autotune import tune_mxfp8_attention
from rtx.self_attention import _checked_index, _plan_key
from tests.test_mxfp8_self_attention import _case, _check, cuda


def test_quick_portfolio():
    for causal in (False, True):
        for width in (64, 128):
            for bound in (2048, 4096):
                args = (16384, 16, bound, width, 2, causal, True)
                budget = 8 * 16384 * 6 * width
                choices = candidates(*args, budget, combined=True)
                assert len(set(choices)) == len(choices)
                quick = [PLANS[i] for i in choices[:8]]
                assert quick[0].name == "default"
                assert sum(p.partial_kv for p in quick) == 1
                assert not any(PLANS[i].partial_kv for i in candidates(*args, budget - 1))
                assert not any(PLANS[i].combined for i in candidates(*args))
                combo = ("combined_long_first" if causal else
                         "combined_single" if bound == 2048 else "combined_traversal")
                assert combo in [p.name for p in quick]


def test_plan_contract_without_launch():
    x = torch.empty(255, 512, device="meta", requires_grad=True)
    q, k, v, o = (torch.empty(512, 512, device="meta") for _ in range(4))
    cu = torch.empty(5, dtype=torch.int32, device="meta")
    config = rtx.MXFP8AttentionConfig()
    tensors = (x, q, k, v, o, None, None, None, None)
    args = (tensors, cu, 2048, 64, False, 1.e-5, config)
    key, _ = _plan_key(args)
    plan = rtx.MXFP8AttentionPlan(key, 0)
    assert plan.name == "default"
    assert _checked_index(plan, args, None, None) == 0
    for index in (True, -1, 9, 13, len(PLANS)):
        with pytest.raises(ValueError, match="incompatible"):
            _checked_index(plan._replace(index=index), args, None, None)
    for change in (dict(max_extra_scratch_bytes=1), dict(qkv_projection="separate"),
                   dict(output_storage="mxfp8"), dict(backward_state="input")):
        with pytest.raises(ValueError, match="incompatible"):
            _checked_index(plan, (*args[:-1], replace(config, **change)), None, None)
    tied = (x, q, q, v, *tensors[4:])
    assert _plan_key((tied, *args[1:]))[0] != key
    assert _plan_key((tensors, cu, 2047, *args[3:]))[0] != key
    assert _plan_key(args, residual=x)[0] != _plan_key(args, residual=x.detach())[0]
    memory = x.detach()
    table = torch.empty(255, 32, device="meta")
    def cross(rope):
        ts = (*tensors, memory, rope, rope)
        return _plan_key((ts, (cu, cu), (2048, 2048), *args[3:]))[0]
    assert cross(table) != cross(None) and cross(None) != key
    with torch.no_grad(), pytest.raises(ValueError, match="incompatible"):
        _checked_index(plan, args, None, None)


def _weights(m):
    return m.q_proj.weight, m.k_proj.weight, m.v_proj.weight, m.out_proj.weight


@cuda
@pytest.mark.parametrize("cross", [False, True])
def test_function_module_shared_search_and_reload(cross, tmp_path, monkeypatch):
    from rtx.autotune import self_attention as tuner

    policy = rtx.AutotunePolicy.preset("quick", max_trials=3, max_seconds=90, calls_per_sample=1)
    tune = dict(autotune_cache_dir=tmp_path, tuning_policy=policy)
    m = rtx.MXFP8Attention(512, device="cuda", rope=False, autotune="balanced", **tune)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kw = dict(cu_seqlens=torch.tensor([0, 0, 64, 128, 256], device="cuda", dtype=torch.int32),
              max_seqlen=128, residual=x)
    a, b = [0, 64, 64, 128], [128, 1, 0, 124]
    if cross:
        kw.update(memory=x[:192].detach().clone().requires_grad_(),
                  cu_seqlens_k=torch.tensor([0, 64, 128, 192, 192], dtype=torch.int32, device="cuda"),
                  max_seqlen_k=64)
        a, b = (a, [64, 64, 64, 0]), (b, [0, 63, 62, 64])
    else:
        m.k_proj.weight = m.q_proj.weight
    opts = dict(head_dim=64, qk_weight=m.qk_weight, log_gain=m.log_gain, **kw)
    def tune_fn(**kwargs):
        return tune_mxfp8_attention(x, *_weights(m), **opts, **tune, **kwargs)
    assert m.plan_for(x, **kw) is None and tune_fn(cache_only=True).index == 0
    assert not list(tmp_path.rglob("*.json"))
    x.grad = torch.ones_like(x)
    if cross:
        m.autotune_(x, **kw, workload_samples=[a, b, a])
        plan = m.plan_for(x, **kw)
    else:
        plan = tune_fn(workload_samples=[a, b, a])
    assert isinstance(plan, rtx.MXFP8AttentionPlan)
    evidence = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert evidence["config"]["plan"] == plan.index
    for rows in evidence["metadata"]["trials"].values():
        assert [row["weight"] for row in rows] == [2, 1]
        assert len(rows[0]["errors"]) == 1 + 1 + int(cross) + len(list(m.parameters()))
    assert torch.all(x.grad == 1) and all(w.grad is None for w in m.parameters())
    monkeypatch.setattr(tuner, "_measure", lambda *args: pytest.fail("unexpected search"))
    m.autotune_(x, **kw, workload_samples=[a, b, a])
    assert m.plan_for(x, **kw) == plan == tune_fn(workload_samples=[a, b, a]) == tune_fn(cache_only=True)
    assert torch.equal(m(x, **kw), rtx.mxfp8_attention(x, *_weights(m), **opts, plan=plan))
    with pytest.raises(ValueError, match="incompatible"):
        m(x.detach(), **kw, plan=plan)
    with pytest.raises(ValueError, match="incompatible"):
        rtx.mxfp8_attention(x, *_weights(m), **opts, plan=plan, causal=True)
    with pytest.raises(ValueError):
        tune_fn(workload_samples=[a, [200, 30, 25, 1]])


@cuda
@pytest.mark.parametrize("cross", [False, True])
def test_explicit_fullgraph_and_replay(cross, tmp_path):
    m, x, kw = _case(2 if cross else 8, 64, cross)
    m = rtx.MXFP8Attention(512, num_kv_heads=m.num_kv_heads, causal=cross, device="cuda")
    if cross:
        kw.update(memory=x[:192].detach().clone().requires_grad_(),
                  cu_seqlens_k=torch.tensor([0, 64, 128, 192, 192], device="cuda", dtype=torch.int32),
                  max_seqlen_k=64, sin_k=kw["sin"][:192], cos_k=kw["cos"][:192])
    opts = dict(head_dim=64, qk_weight=m.qk_weight, log_gain=m.log_gain, causal=cross, **kw)
    seed = tune_mxfp8_attention(x, *_weights(m), **opts, cache_only=True, autotune_cache_dir=tmp_path)
    name = "combined_long_first" if cross else "combined_single"
    plan = seed._replace(index=next(i for i, p in enumerate(PLANS) if p.name == name))
    def call(x):
        return rtx.mxfp8_attention(x, *_weights(m), **opts, plan=plan)
    compiled = torch.compile(call, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    dy = torch.randn_like(x)
    leaves = (x, *m.parameters()) + ((kw["memory"],) if cross else ())
    def evaluate(y):
        return y, *torch.autograd.grad(y, leaves, dy)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            evaluate(compiled(x))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = evaluate(compiled(x))
        for i in range(2):
            if i:
                kw["cu_seqlens"].copy_(torch.tensor([0, 128, 129, 129, 256]))
                if cross:
                    kw["cu_seqlens_k"].copy_(torch.tensor([0, 0, 64, 128, 192]))
            dy.normal_()
            graph.replay()
            ref = evaluate(m(x, **kw))
            _check(actual, ref, .02)
            _check(evaluate(m(x, **kw, plan=plan)), ref)
    stream.synchronize()


def test_compiler_settings():
    from rtx.autotune.self_attention import _compiler_options
    assert _compiler_options(None) is None
    assert _compiler_options({}) == {"triton.cudagraphs": False}
    with pytest.raises(ValueError, match="cudagraphs"):
        _compiler_options({"triton.cudagraphs": True})
    with pytest.raises(TypeError, match="scalar"):
        _compiler_options({"options": []})


@cuda
def test_compiled_calibration_cache_identity(tmp_path, monkeypatch):
    from rtx.autotune import self_attention as tuner

    policy = rtx.AutotunePolicy.preset("quick", max_trials=2, max_seconds=90, calls_per_sample=1)
    options = dict(autotune_cache_dir=tmp_path, tuning_policy=policy)
    m, x, batch = _case(2, 64, True, autotune="balanced", **options)
    m.autotune_(x, **batch, compile_options={})
    plan = m.plan_for(x, **batch)
    kwargs = dict(**batch, qk_weight=m.qk_weight, log_gain=m.log_gain, head_dim=64, causal=True)
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert len(json.loads(files[0].read_text())["metadata"]["trials"]) == 1
    def fail(*a):
        pytest.fail("recompiled on cache hit")
    with monkeypatch.context() as ctx:
        ctx.setattr(tuner, "_measure", fail)
        assert plan == tune_mxfp8_attention(x, *_weights(m), **kwargs, **options,
                                           compile_options={"triton.cudagraphs": False})
    tune_mxfp8_attention(x, *_weights(m), **kwargs, **options)
    assert len(list(tmp_path.rglob("*.json"))) == 2


@cuda
@pytest.mark.parametrize("cross", [False, True])
def test_legacy_functions_and_modules_accept_plan(cross, tmp_path):
    if cross:
        from tests.test_mxfp8_cross_attention import _cross
        m, x, memory, kw = _cross([0, 17, 54], [128, 12, 23], autotune="cache", autotune_cache_dir=tmp_path)
        fn, args = rtx.mxfp8_cross_attention, (x, memory)
    else:
        m, x, kw = _case(autotune="cache", autotune_cache_dir=tmp_path)
        fn, args = rtx.mxfp8_self_attention, (x,)
    m.autotune_(*args, **kw)
    plan = m.plan_for(*args, **kw)
    assert plan.name == "default"
    y = fn(*args, *_weights(m), **kw, head_dim=64, qk_weight=m.qk_weight, log_gain=m.log_gain, plan=plan)
    assert torch.equal(y, m(*args, **kw, plan=plan))
    with torch.no_grad(), pytest.raises(ValueError, match="incompatible"):
        m(*args, **kw, plan=plan)
