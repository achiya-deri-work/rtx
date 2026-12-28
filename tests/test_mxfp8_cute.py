"""Control the numerical policy independently of the SM120 implementation."""

import pytest
import torch

from rtx import _mxfp8_cute as mx

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires SM120"
)
CONTROL = mx.Plan(0, 0, 0, 0, 0)


def inputs(h, d, device):
    x = torch.randn(201, 8 + 2 * h, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 65, 65, 201], device=device, dtype=torch.int32)
    w = torch.ones(2, 1, d, device=device, requires_grad=True)
    g = torch.zeros(8, 1, 1, device=device, requires_grad=True)
    a = torch.randn(201, d // 2, device=device)
    return x, cu, (w, g, a.sin(), a.cos())


def test_meta():
    x, cu, tables = inputs(2, 64, "meta")
    q, k, v = x.split([8, 2, 2], 1)
    y = mx.attention(q, k, v, cu, 136, tables=tables)
    assert y.shape == q.shape
    grads = torch.autograd.grad(y.sum(), (x, *tables[:2]))
    assert [a.shape for a in grads] == [a.shape for a in (x, *tables[:2])]
    with pytest.raises(ValueError):
        mx.attention(q, k, v, cu, 136, plan=mx.Plan(forward=-1))


def compare(actual, ref):
    for a, b in zip(actual, ref, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        diff = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1.0e-8)
        assert diff < 0.003, diff


@gpu
@pytest.mark.parametrize(
    "h,d,causal,mode,rotary,plan",
    [
        (8, 64, False, 1, True, mx.Plan(2, 1, 2, 6, 1)),
        (8, 64, False, 0, False, mx.Plan(2, 2, 2, 3, 0)),
        (8, 64, False, 0, False, mx.Plan(2, 9, 4, 41, 0)),
        (8, 64, False, 0, True, mx.Plan(2, 9, 4, 42, 7)),
        (8, 64, False, 0, True, mx.Plan(2, 9, 4, 43, 6)),
        (8, 64, False, 0, False, mx.Plan(2, 9, 4, 44, 0)),
        (2, 64, True, 2, True, mx.Plan(1, 4, 1, 2, 2)),
        (8, 128, True, 1, False, mx.Plan(2, 1, 2, 6, 0)),
        (2, 128, False, 2, True, mx.Plan(2, 2, 2, 3, 3)),
        (8, 64, False, 2, True, mx.Plan(1, 0, 2, 0, 1)),
        (8, 64, True, 1, False, mx.Plan(0, 1, 0, 1, 0)),
        (2, 64, True, 2, True, mx.Plan(2, 19, 2, 19, 1)),
        (2, 128, True, 1, True, mx.Plan(2, 18, 2, 20, 1)),
        (8, 128, True, 0, False, mx.Plan(2, 20, 2, 24, 0)),
    ],
)
def test_reference(h, d, causal, mode, rotary, plan):
    torch.manual_seed(731)
    x, cu, tables = inputs(h, d, "cuda")
    if not rotary:
        tables = ()
    q, k, v = x.split([8, h, h], 1)
    dy = torch.randn(201, 8, d * 2, device=x.device, dtype=x.dtype)[..., ::2]

    def run(p):
        y = mx.attention(q, k, v, cu, 136, tables=tables, mode=mode, causal=causal, plan=p)
        return (y, *torch.autograd.grad(y, (q, k, v, *tables[:2]), dy))

    compare(run(plan), run(CONTROL))


@gpu
@pytest.mark.parametrize("warps", [2, 4, 8])
def test_square(warps):
    x, cu, _ = inputs(8, 64, "cuda")
    k = x.detach()[:, 8:16]
    k[:32].zero_()
    k[32, 0, 0] = 448.0
    k[64, 0, 0] = 450.0
    ref = mx._pack(k, cu, 136, True, 0)
    a, b, g = mx._pack(k, cu, 136, True, warps)
    torch.testing.assert_close(a, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(b, ref[1], rtol=0, atol=0)
    assert (g[:32] == 1).all()
    torch.testing.assert_close(g, ref[2], rtol=0.001, atol=0)


@gpu
def test_compiled():
    x, cu, tables = inputs(8, 64, "cuda")

    def run(x, cu):
        q, k, v = x.chunk(3, 1)
        return mx.attention(q, k, v, cu, 160, tables=tables, mode=2)

    compiled = torch.compile(run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    for offsets in (cu, torch.tensor([0, 41, 91, 201], device="cuda", dtype=torch.int32)):
        dy = torch.randn_like(x[:, :8])

        def grads(y, dy=dy):
            return (y, *torch.autograd.grad(y, (x, *tables[:2]), dy))

        compare(grads(compiled(x, offsets)), grads(run(x, offsets)))


@gpu
def test_dispatch():
    x, cu, _ = inputs(8, 64, "cuda")
    args = (*x.detach().chunk(3, 1), cu, 136, 1, False, [], 1.0e-6, list(mx.Plan(2, 1, 2, 6, 0)))
    state = mx._forward(*args)
    back = (torch.randn_like(state[0]), cu, state, [], 136, 1, False, args[-1])
    for op, values in ((mx._forward, args), (mx._backward, back)):
        result = torch.library.opcheck(op, values)
        assert all(x == "SUCCESS" for x in result.values())


@gpu
def test_profile(tmp_path):
    from rtx.autotune._cute_panels import candidates, tune
    from rtx.autotune.effort import AutotunePolicy

    x, cu, tables = inputs(8, 64, "cuda")
    args = (*x.chunk(3, 1), cu, 136)
    opts = {
        "tables": tables,
        "tuning_policy": AutotunePolicy.preset("quick", max_trials=2, max_seconds=60),
        "autotune_cache_dir": tmp_path,
        "workload_samples": [[65, 0, 136], [40, 61, 100]],
    }
    plan = tune(*args, **opts)
    assert plan in candidates(True)
    assert plan == tune(*args, **opts, cache_only=True)
    assert list(tmp_path.rglob("*.json"))
    assert tune(*args, **dict(opts, workload_samples=[[65, 0, 136]]), cache_only=True) == mx.native_plan(64)
    with pytest.raises(ValueError):
        tune(*args, workload_samples=[[1, 1, 1]])


@pytest.mark.parametrize("d", [64, 128])
def test_search(d):
    from rtx.autotune._cute_panels import candidates

    plans = candidates(True, d)
    assert plans[:2] == (CONTROL, mx.native_plan(d))
    assert len(plans) == len(set(plans))
    assert all(all(p) for p in plans[1:])
    assert any(0 in p for p in candidates(True, d, True)[1:])
    assert all(p.inverse == 0 for p in candidates(False, d))
    if d == 128:
        assert all(mx.FWD[p.forward].rows == 16 for p in plans[1:])
    assert len({mx.describe(p)["backward"]["options"] for p in plans[1:5]}) > 1
    assert any("--override-directive-values" in mx.describe(p)["pack"]["options"] for p in plans[1:])


@pytest.mark.parametrize("d", [64, 128])
def test_causal_selection(d):
    from rtx.autotune._cute_panels import _opening, candidates

    opts = {"causal": True, "batch": 32, "bound": 512}
    mha = candidates(True, d, hk=8, **opts)
    gqa = candidates(True, d, hk=2, **opts)
    for hk, plans in ((8, mha), (2, gqa)):
        # Every first-round winner must have its neighbors in the search space.
        assert plans[1:6] == _opening(d, True, hk, **opts)
    assert all(mx.BWD[p.backward].group == 1 for p in mha[1:])
    assert mx.BWD[gqa[1].backward].group == 4
    assert any(mx.BWD[p.backward].vector_kv for p in gqa[1:])
    x, cu, tables = inputs(8, d, "meta")
    with pytest.raises(ValueError, match="grouped backward"):
        mx.attention(*x.chunk(3, 1), cu, 136, tables=tables, causal=True, plan=gqa[1])


@gpu
@pytest.mark.parametrize(
    "d,h,causal,mode", [(64, 8, False, 0), (64, 2, True, 2), (128, 8, False, 1), (128, 2, True, 0)]
)
def test_full_tiles(d, h, causal, mode):
    torch.manual_seed(117)
    x = torch.randn(512, 8 + 2 * h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v = x.split([8, h, h], 1)
    dy = torch.randn_like(q)
    cu = torch.tensor([0, 256, 512], device="cuda", dtype=torch.int32)

    def run(bound, plan):
        out = mx.attention(q, k, v, cu, bound, mode=mode, causal=causal, plan=plan)
        return (out, *torch.autograd.grad(out, (q, k, v), dy))

    full = run(256, None)
    compare(full, run(256, CONTROL))
    # Raising only the bound must reenable predication without changing the math.
    compare(full, run(257, None))
    if not causal and h == 8:
        native = mx.native_plan(d, False)
        assert mx.BWD[native.backward].prefetch_stats
        direct = native._replace(backward=9 if d == 128 else 8)
        compare(full, run(256, direct))
        compare(full, run(257, direct))
    if causal and h == 2:
        grouped = mx.native_plan(d, False, hk=h, causal=True, bound=256, batch=32)
        compare(full, run(256, grouped))


@gpu
@pytest.mark.parametrize("d,plan", [(64, mx.Plan(5, 13, 4, 17, 4)), (128, mx.Plan(4, 11, 5, 16, 5))])
def test_compiler_variants(d, plan):
    torch.manual_seed(131)
    x, cu, tables = inputs(8, d, "cuda")
    q, k, v = x.chunk(3, 1)
    dy = torch.randn_like(q)

    def run(p):
        out = mx.attention(q, k, v, cu, 136, tables=tables, mode=2, plan=p)
        return (out, *torch.autograd.grad(out, (q, k, v, *tables[:2]), dy))

    compare(run(plan), run(CONTROL))


@gpu
@pytest.mark.parametrize("d,mode", [(64, 1), (128, 2)])
def test_gain_prefetch(d, mode):
    from rtx.autotune._cute_panels import candidates

    x, cu, tables = inputs(2, d, "cuda")
    q, k, v = x.split([8, 2, 2], 1)
    native = mx.native_plan(d, hk=2)
    direct = native._replace(forward=22 if d == 128 else 23)
    assert direct in candidates(True, d, mode=mode, hk=2)
    assert direct not in candidates(True, d, mode=0, hk=2)

    def forward(plan):
        return mx._forward(
            q.detach(),
            k.detach(),
            v.detach(),
            cu,
            136,
            mode,
            False,
            [t.detach() for t in tables],
            1.0e-6,
            list(plan),
        )

    # Includes partial K tiles, a zero-length sequence and an odd start.
    torch.testing.assert_close(forward(direct), forward(native), rtol=0, atol=0)


@gpu
def test_unaligned_row_statistics():
    x = torch.randn(256, 24, 64, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 256], device="cuda", dtype=torch.int32)
    plan = list(mx.native_plan(64, False))
    state = mx._forward(*x.chunk(3, 1), cu, 256, 1, False, [], 1.0e-6, plan)
    dy = torch.randn_like(state[0])
    expected = mx._backward(dy, cu, state, [], 256, 1, False, plan)
    inv = state[2]
    state[2] = inv.new_empty(inv.numel() + 1)[1:].view_as(inv).copy_(inv)
    compare(mx._backward(dy, cu, state, [], 256, 1, False, plan), expected)


def test_unique_full_panel_trials():
    from rtx.autotune._cute_panels import _distinct_trials

    native = mx.native_plan(128)
    plans = (native, native._replace(backward=9), native._replace(forward=11))
    assert list(_distinct_trials([0, 1, 2], plans, True)) == [0, 2]
    assert list(_distinct_trials([1, 0, 2], plans, True)) == [1, 2]
    assert list(_distinct_trials([0, 1, 2], plans, False)) == [0, 1, 2]


def test_deduplicate_legalized_grid_and_pack():
    from rtx.autotune._cute_panels import _distinct_trials

    p = mx.native_plan(128, False, causal=True, batch=17, bound=512)
    plans = (p, p._replace(forward=18), p._replace(pack=4))
    assert list(_distinct_trials(range(3), plans, False, 17)) == [0, 2]
    assert list(_distinct_trials(range(3), plans, False, 16)) == [0, 1, 2]
    assert list(_distinct_trials(range(3), plans, False, 17, pack_active=False)) == [0]


@pytest.mark.parametrize("trials", [1, 2, 8, 16, 32, 64])
def test_native_baseline_and_trial_budget(monkeypatch, trials):
    from rtx.autotune import AutotunePolicy
    from rtx.autotune import _cute_panels as tuner

    seen = []

    def measure(examples, choices, policy, *, workspace):
        assert choices[0] == 0 and len(choices) == 2
        seen.append(choices[1])
        return 0, {}

    monkeypatch.setattr(tuner.attention_plans, "measure", measure)
    for d, hk, batch, bound, causal in [(64, 8, 16, 1024, False), (128, 2, 17, 512, True)]:
        plans = tuner.candidates(False, d, hk=hk, causal=causal, batch=batch, bound=bound)
        plans = (plans[1], plans[0], *plans[2:])
        seen.clear()
        winner, results = tuner._search(
            [], plans, AutotunePolicy(max_trials=trials), d, False, False, hk, causal, batch, bound, 0, False
        )
        assert winner == 0 and not results
        assert len(set(seen)) == len(seen) == trials - 1
        assert 0 not in seen


@gpu
def test_public_tuning_and_compiled_reuse(tmp_path, monkeypatch):
    import json

    import rtx
    from rtx.autotune import AutotunePolicy, attention_plans, tune_mxfp8_flash_attention

    x, cu, _ = inputs(2, 128, "cuda")
    args = x.split([8, 2, 2], 1)
    kw = {"cu_seqlens_q": cu, "max_seqlen_q": 136, "causal": True}
    profiles = [[65, 0, 136], [40, 61, 100], [65, 0, 136]]
    opts = {
        "tuning_policy": AutotunePolicy.preset("quick", max_trials=3, max_seconds=60),
        "autotune_cache_dir": tmp_path,
        "workload_samples": profiles,
    }

    def prepare(**extra):
        return tune_mxfp8_flash_attention(*args, **kw, **(opts | extra))

    native = prepare(cache_only=True)
    assert native.schedule == mx.native_plan(128, False, hk=2, causal=True)
    assert not list(tmp_path.rglob("*.json"))
    plan = prepare()
    (file,) = tmp_path.rglob("*.json")
    data = json.loads(file.read_text())
    assert data["metadata"]["trials"]
    for rows in data["metadata"]["trials"].values():
        assert sorted(r["weight"] for r in rows) == [1, 2]
        assert tuple(rows[0]["baseline_indices"]) == native.schedule
    monkeypatch.setattr(attention_plans, "measure", lambda *a, **kw: pytest.fail("unexpected timing"))
    assert prepare(workload_samples=profiles[1:] + profiles[:1]) == plan
    assert prepare(workload_samples=profiles[:2], cache_only=True) == native
    assert prepare(workload_samples=None, cache_only=True) == native
    assert prepare(cache_only=True) == plan
    data["config"]["plan"] = -1
    file.write_text(json.dumps(data))
    assert prepare(cache_only=True) == native

    def call(x, cu):
        q, k, v = x.split([8, 2, 2], 1)
        return rtx.mxfp8_flash_attention(q, k, v, cu_seqlens_q=cu, max_seqlen_q=136, causal=True, plan=plan)

    compiled = torch.compile(call, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    for offsets in (cu, cu.new_tensor([0, 40, 101, 201])):
        dy = torch.randn_like(args[0])

        def gradients(y, dy=dy):
            return y, torch.autograd.grad(y, x, dy)[0]

        compare(gradients(compiled(x, offsets)), gradients(call(x, offsets)))

    for change in (
        {"causal": False},
        {"scale": -1.0},
        {"max_seqlen_q": 137},
        {"cu_seqlens_k": cu.clone(), "max_seqlen_k": 136},
    ):
        with pytest.raises(ValueError, match="plan"):
            rtx.mxfp8_flash_attention(*args, **(kw | change), plan=plan)
    with pytest.raises(ValueError, match="schedule"):
        rtx.mxfp8_flash_attention(*args, **kw, plan=plan._replace(schedule=(True, 0, 0, 0, 0)))
    with torch.no_grad(), pytest.raises(RuntimeError, match="gradients enabled"):
        prepare()


def test_tuner_rejects_missing_offsets():
    from rtx.autotune import tune_mxfp8_flash_attention

    x, _, _ = inputs(8, 64, "meta")
    with pytest.raises(ValueError, match="packed"):
        tune_mxfp8_flash_attention(*x.chunk(3, 1), cu_seqlens_q=None, max_seqlen_q=136)


@gpu
def test_ragged_statistics_plan_long_sequence_fallback():
    # A single warp's scale cache can hold 32 tiles. An explicit plan must
    # fall back instead of reading tile 0 again when it reaches tile 32.
    torch.manual_seed(27)
    x = torch.randn(1152, 24, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q, k, v = x.chunk(3, 1)
    cu = torch.tensor([0, 1, 1152], device="cuda", dtype=torch.int32)
    dy = torch.randn_like(q)

    def run(bwd):
        y = mx.attention(q, k, v, cu, 1151, plan=mx.Plan(2, 9, 4, bwd, 0))
        return (y, *torch.autograd.grad(y, (q, k, v), dy))

    ref = run(29)
    for bwd in (41, 43, 44):
        compare(run(bwd), ref)
