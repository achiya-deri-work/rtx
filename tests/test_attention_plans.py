"""Panel plans, workload calibration and persistent winner contracts."""
import pytest
import torch
import rtx
from rtx._qk_mxfp8_schedule import candidates, panel_plan, PANELS
from rtx.self_attention import _run
from tests.test_mxfp8_self_attention import _case, _check, cuda


def test_panel_legality():
    assert 1 in candidates(4096, 4, 1024, 64, 8, False, True)
    assert 1 not in candidates(4095, 4, 1024, 64, 8, False, True)
    assert 3 not in candidates(1024, 3, 512, 128, 2, False, True)
    assert 2 in candidates(32768, 4, 8192, 64, 2, False, True)
    assert 2 not in candidates(32768, 4, 8192, 64, 8, False, True)
    assert candidates(1024, 3, 2048, 128, 2, True, False) == (0, 11, 6)
    assert 9 not in candidates(1024, 4, 512, 128, 2, True, True)
    assert 9 in candidates(1024, 4, 512, 128, 2, True, True, 6*1024**2)
    assert 9 not in candidates(1001, 4, 512, 128, 2, True, True, 6*1024**2-1)
    for args in [(3, 8, 3), (-1, 8, 4), (1, 6, 4), (True, 8, 4)]:
        with pytest.raises(ValueError):
            panel_plan(*args)


@cuda
@pytest.mark.parametrize("hk,d,causal,uniform", [
    (8, 64, False, True), (2, 64, True, True), (2, 64, False, False), (8, 64, True, False),
    (8, 128, True, True), (8, 128, False, False), (2, 128, True, False), (2, 128, False, True)])
def test_all_panel_plans(hk, d, causal, uniform):
    m, x, kw = _case(hk, d, causal)
    if uniform:
        kw.update(cu_seqlens=torch.arange(5, device="cuda", dtype=torch.int32)*64, max_seqlen=64)
    if not uniform and d == 128:
        kw.update(max_seqlen=1024)
    args = m._arguments(x, **kw)
    dy = torch.randn_like(x)
    def run(plan):
        y = _run(*args, PANELS, plan)
        return y, *torch.autograd.grad(y, (x, *m.parameters()), dy)
    ref = run(0)
    for plan in candidates(len(x), 4, kw["max_seqlen"], d, hk, causal, True, 1 << 25):
        _check(run(plan), ref, .005)


def test_bucket_and_profile():
    from rtx._qk_mxfp8_schedule import panel_bucket
    from rtx.autotune.self_attention import _profile

    assert panel_bucket(16001, 16, 2020) == panel_bucket(16384, 16, 2048)
    assert panel_bucket(16384, 16, 1024) != panel_bucket(16383, 16, 1024)
    assert panel_bucket(1023, 3, 1023) != panel_bucket(1023, 3, 1024)
    assert _profile([(0, 1, 127, 128)], 256, 4, 128) == [[0, 1, 127, 128]]
    for rows in [[], [(0, 0, 0, 0)], [(1, 2, 3)], [(128, 128, 1, 0)],
                 [(0, -1, 1, 1)], [(1, 1, 1, 129)], [(True, 2, 3, 4)]]:
        with pytest.raises(ValueError):
            _profile(rows, 256, 4, 128)


def test_promotion_requires_aggregate_and_limits_regressions():
    from rtx.autotune.attention_plans import _score

    def row(t, weight=1):
        return dict(weight=weight, timing=dict(median_us=dict(A=100, B=t), block_speedups=[100/t]*4))
    assert _score([row(94, 2), row(102)], 0) > 1
    assert _score([row(94), row(102, 2)], 0) is None
    assert _score([row(90, 5), row(104)], 0) is None
    noisy = row(94)
    noisy['timing']['block_speedups'][0] = .98
    assert _score([noisy], 0) is None
    for bad in (float("inf"), float("nan"), 0):
        noisy["timing"]["block_speedups"][0] = bad
        assert _score([noisy], 0) is None


@cuda
def test_multi_pack_policy_reload_and_cache_miss(tmp_path, monkeypatch):
    from rtx.autotune import self_attention as tuner
    import json

    policy = rtx.AutotunePolicy.preset("quick", max_trials=3, calls_per_sample=1)
    options = dict(autotune_cache_dir=tmp_path, tuning_policy=policy)
    m, x, kw = _case(autotune="balanced", **options)
    x.grad = torch.ones_like(x)
    a = (0, 64, 64, 128)
    b = (128, 1, 0, 124)
    m.autotune_(x, **kw, workload_samples=[a, b, a])
    assert torch.all(x.grad == 1) and all(p.grad is None for p in m.parameters())
    evidence = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert evidence["config"]["profile"] == list(map(list, (a, b, a)))
    assert len(evidence["metadata"]["trials"]) == 2
    for trials in evidence["metadata"]["trials"].values():
        assert [trial["weight"] for trial in trials] == [2, 1]
    monkeypatch.setattr(tuner, "_measure", lambda *args: pytest.fail("unexpected search"))
    cache, _, _ = _case(autotune="cache", **options)
    cache.load_state_dict(m.state_dict())
    cache.autotune_(x, **kw)
    assert cache._plans == m._plans
    for n in (256, 253):
        batch = dict(kw, sin=kw["sin"][:n], cos=kw["cos"][:n],
                     cu_seqlens=torch.tensor([0, 128, 129, 129, n], dtype=torch.int32, device="cuda"))
        assert torch.equal(m(x[:n], **batch), cache(x[:n], **batch))
    assert len(m._plans) == 1
    with torch.no_grad():
        cache(x, **kw)
    assert len(cache._plans) == 2 and len(list(tmp_path.rglob("*.json"))) == 1


@cuda
@pytest.mark.parametrize("length,hk,d,causal", [
    (512, 2, 64, False), (1024, 8, 64, False), (2048, 8, 64, True),
    (4096, 2, 64, True), (8192, 8, 64, False), (1024, 2, 128, True),
])
def test_uniform_vs_offsets_at_scale(length, hk, d, causal):
    m = rtx.MXFP8SelfAttention(512, num_kv_heads=hk, head_dim=d, causal=causal, device="cuda")
    t = 4 * length
    x = torch.randn(t, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    pos = torch.randn(t, d//2, device="cuda")
    cu = torch.arange(5, device="cuda", dtype=torch.int32) * length
    args = m._arguments(x, pos.sin(), pos.cos(), cu, length)
    dy = torch.randn_like(x)

    def step(plan):
        y = _run(*args, PANELS, plan)
        return y, *torch.autograd.grad(y, (x, *m.parameters()), dy)

    _check(step(1), step(0), .005)


@cuda
@pytest.mark.parametrize("plan", [2, 5, 7, 11])
def test_explicit_plan_compiled_and_replayed(plan):
    m, x, kw = _case(2, 64, plan == 11)
    dy = torch.randn_like(x)
    leaves = (x, *m.parameters())

    def call(x):
        return _run(*m._arguments(x, **kw), PANELS, plan)

    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    for lengths in ([0, 0, 31, 128, 256], [0, 127, 128, 129, 256]):
        kw["cu_seqlens"].copy_(torch.tensor(lengths, dtype=torch.int32))
        actual = compiled(x)
        reference = m(x, **kw)
        _check((actual, *torch.autograd.grad(actual, leaves, dy)),
               (reference, *torch.autograd.grad(reference, leaves, dy)), .01)


@cuda
def test_search_reuses_distinct_graph_pools_across_trials():
    from rtx.autotune import attention_plans as plans

    workspace = plans.TrialWorkspace()
    policy = rtx.AutotunePolicy.preset("quick")
    x = torch.ones(4096, device="cuda")

    def run(plan):
        return (x + (2 if plan == 2 else 1),)

    first = None
    for plan in (1, 2, 1):
        x.add_(1)
        _, results = plans.measure([(1, run)], (0, plan), policy, workspace=workspace)
        # Aliasing the live reference with the challenger would admit plan 2.
        assert (plan in results) == (plan == 1)
        pools = workspace.baseline.pool(), workspace.challenger.pool()
        assert pools[0] != pools[1]
        if first is None:
            first = pools
        assert pools == first


@cuda
def test_seed_only_capture_finishes_before_return():
    from rtx.autotune.attention_plans import _capture

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        def delayed(plan):
            torch.cuda._sleep(5_000_000)
            return (torch.ones(1, device="cuda"),)
        graph, result = _capture(delayed, 0, 1)
        assert stream.query()
        assert result[0].item() == 1
        graph.reset()
