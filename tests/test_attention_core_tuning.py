"""CuTe search at the projected attention boundary."""

import json

import pytest
import torch

import rtx
from rtx import _mxfp8_cute as mx
from rtx._attention_projection import BACKWARD_STRIDE, CORE_STRIDE, PANEL_STRIDE
from rtx._qk_mxfp8_schedule import PANELS, core_axes
from rtx.autotune import attention_core as tuner
from rtx.self_attention import _plan_choices, _plan_key, _run, _valid_plan
from tests.test_mxfp8_cross_attention import _cross, _reference
from tests.test_mxfp8_self_attention import _case, _check, cuda


def geometry(heads=12, hk=12, d=64, batch=60, length=512, causal=False):
    cfg = rtx.MXFP8AttentionConfig(projection_precision="mxfp8")
    layer = rtx.MXFP8SelfAttention(
        heads * d, heads, num_kv_heads=hk, config=cfg, device="meta", causal=causal
    )
    x = torch.empty(batch * length, heads * d, device="meta", dtype=torch.bfloat16)
    cu = torch.empty(batch + 1, device="meta", dtype=torch.int32)
    tables = torch.empty(x.size(0), d // 2, device="meta")
    args = (
        (
            x,
            layer.q_proj.weight,
            layer.k_proj.weight,
            layer.v_proj.weight,
            layer.out_proj.weight,
            layer.qk_weight,
            layer.log_gain,
            tables,
            tables,
        ),
        cu,
        length,
        d,
        causal,
        1.0e-5,
        cfg,
    )
    return args, _plan_key(args)[1]


def test_sparse_303m_core_is_reachable_and_composes_with_qkv():
    args, mask = geometry()
    choices = _plan_choices(args, mask)
    assert choices == (0, 27)
    base = 27 + PANEL_STRIDE
    options = tuner._proposals(args, mask, base)
    assert len(set(options)) == len(options) >= 12
    assert all(i % CORE_STRIDE == base for i in options)
    assert all(_valid_plan(i, choices, args[-1], mask, args=args) for i in options)
    assert all((i // CORE_STRIDE) // BACKWARD_STRIDE != 33 for i in options)
    for i in (base + 37 * BACKWARD_STRIDE * CORE_STRIDE, base + 28 * CORE_STRIDE, -1):
        assert not _valid_plan(i, choices, args[-1], mask, args=args)
    assert not _valid_plan(options[0], choices, args[-1], (False,) * 9, args=args)
    assert all(
        i // CORE_STRIDE < BACKWARD_STRIDE
        for i in tuner._proposals(args, (False,) * 9, base)
    )


def test_axes_are_legal_and_compiler_choices_are_real():
    assert len(mx.FWD) <= BACKWARD_STRIDE
    for hq in (4, 8, 12, 16, 24, 32):
        for hk in range(1, hq + 1):
            if hq % hk:
                continue
            for d in (64, 128):
                for batch in (1, 3, 4, 25, 60):
                    f, b = core_axes(d, hq, hk, True, batch, True)
                    assert any(mx.FWD[i].persistent for i in f)
                    assert any(mx.COMPILERS[mx.FWD[i].compiler].registers for i in f)
                    assert {mx.BWD[i].warps * 16 for i in b} == {64, 128}
                    assert all(hq % (hk * mx.BWD[i].group) == 0 for i in b)
                    assert all(
                        mx.BWD[i].raster not in (3, 4) or batch % mx.BWD[i].raster == 0
                        for i in b
                    )
                    assert all(mx.FWD[i].raster != 4 or batch % 4 == 0 for i in f)
                    assert all(mx.FWD[i].rows == 16 or d == 64 for i in f)


def test_short_causal_gqa_preserves_direct_kv_writes():
    args, mask = geometry(8, 2, 128, 16, 512, True)
    for index in tuner._proposals(args, mask, 27):
        bwd = index // CORE_STRIDE // BACKWARD_STRIDE
        assert not bwd or mx.BWD[bwd].group == 4
    assert not _valid_plan(
        27 + CORE_STRIDE * 37 * BACKWARD_STRIDE, (0, 27), args[-1], mask, args=args
    )


def test_panel_rejects_unavailable_core():
    args, mask = geometry(8, 2, 128, 4, 2048, True)
    choices = _plan_choices(args, mask)
    assert not _valid_plan(CORE_STRIDE * 11, choices, args[-1], mask, args=args)
    assert not tuner._proposals(args, mask, 0)
    assert _valid_plan(
        27 + CORE_STRIDE * 37 * BACKWARD_STRIDE, choices, args[-1], mask, args=args
    )


@pytest.mark.parametrize("limit", [6, 8, 16, 32, 64])
def test_shared_budget_and_whole_pack_composition(monkeypatch, limit):
    args, mask = geometry()
    examples = [(2, None), (1, None)]
    tested = []

    def opening(p):
        tested.extend(range(p.max_trials))
        return 27, {}, {"projection_screen": {}}

    def measure(sample, choices, policy, *, workspace, baseline):
        assert sample is examples and choices[0] == baseline == 27
        tested.extend(choices[1:])
        rows = {}
        for i in choices[1:]:
            gain = (
                1.015 if i // CORE_STRIDE % 32 == 0 or i // CORE_STRIDE < 32 else 1.04
            )
            timing = {
                "median_us": {"A": 100, "B": 100 / gain},
                "block_speedups": [gain] * 4,
            }
            rows[i] = [{"weight": w, "timing": timing} for w, _ in sample]
        return (choices[1] if gain > 1.03 else baseline), rows

    monkeypatch.setattr(tuner.attention_plans, "measure", measure)
    policy = rtx.AutotunePolicy.preset("quick", max_trials=limit)
    winner, results, metadata = tuner.measure(
        args, mask, examples, (0, 27), policy, opening
    )
    assert len(tested) <= limit
    assert set(results) == set(metadata["core_trials"])
    assert (winner != 27) == (limit >= 16)
    if winner != 27:
        assert winner in results


@cuda
@pytest.mark.parametrize(
    "d,hk,causal,fwd,bwd",
    [
        (64, 2, True, 25, 36),
        (128, 2, False, 24, 37),
        (64, 8, False, 27, 34),
        (128, 8, True, 13, 35),
    ],
)
def test_cross_oracle(d, hk, causal, fwd, bwd):
    qs, ks = [0, 63, 129, 1, 71, 34], [17, 0, 33, 128, 193, 11]
    m, x, mem, kw = _cross(qs, ks, d, hk, causal)
    args = m._arguments(x, mem, **kw)
    key, _mask = _plan_key(args)
    base = 27
    plan = rtx.MXFP8AttentionPlan(
        key, base + CORE_STRIDE * (fwd + BACKWARD_STRIDE * bwd)
    )
    dy = torch.randn(len(x), 1024, device="cuda", dtype=x.dtype)[:, ::2]
    leaves = (x, mem, *m.parameters())

    def evaluate(y):
        return (y, *torch.autograd.grad(y, leaves, dy.to(y.dtype)))

    act = evaluate(m(x, mem, plan=plan, **kw))
    ref = evaluate(_run(*args, PANELS, base))
    _check(act, ref)
    expected = evaluate(_reference(m, x, mem, kw, qs, ks))
    for a, b, tol in zip(
        act,
        expected,
        (0.10, 0.14, 0.14, 0.20, 0.30, 0.14, 0.14, 0.14, 0.14),
        strict=True,
    ):
        _check((a,), (b,), tol)


@cuda
def test_pack_weights_cache_compile_and_changed_offsets(tmp_path, monkeypatch):
    opts = {
        "autotune_cache_dir": tmp_path,
        "tuning_policy": rtx.AutotunePolicy.preset("quick", calls_per_sample=1),
    }
    # A native-only layout guarantees a CuTe anchor regardless of timings.
    m, x, kw = _case(2, 64, True, num_heads=12, autotune="balanced", **opts)
    a, b = [0, 31, 97, 128], [125, 0, 1, 127]
    m.autotune_(x, **kw, workload_samples=[a, b, a])
    p = m.plan_for(x, **kw)
    evidence = json.loads(next(tmp_path.rglob("*.json")).read_text())["metadata"]
    assert evidence["core_trials"]
    for i in evidence["core_trials"]:
        reports = evidence["trials"][str(i)]
        assert [z["weight"] for z in reports] == [2, 1]
        assert reports[0]["core_overrides"]
    assert x.grad is None and all(v.grad is None for v in m.parameters())
    from rtx.autotune import self_attention

    monkeypatch.setattr(
        self_attention, "_measure", lambda *a: pytest.fail("unexpected retune")
    )
    fresh, _, _ = _case(2, 64, True, num_heads=12, autotune="cache", **opts)
    fresh.autotune_(x, **kw, workload_samples=[a, b, a])
    assert fresh.plan_for(x, **kw) == p
    plan = p._replace(index=27 + CORE_STRIDE * (25 + BACKWARD_STRIDE * 36))
    fn = torch.compile(
        m, dynamic=False, fullgraph=True, options={"triton.cudagraphs": False}
    )
    leaves = (x, *m.parameters())
    dy = torch.randn_like(x)
    for offsets in ([0, 0, 31, 128, 256], [0, 127, 128, 129, 256]):
        kw["cu_seqlens"].copy_(
            torch.tensor(offsets, device=x.device, dtype=torch.int32)
        )
        y = fn(x, plan=plan, **kw)
        ref = m(x, plan=p._replace(index=27), **kw)
        _check(
            (y, *torch.autograd.grad(y, leaves, dy)),
            (ref, *torch.autograd.grad(ref, leaves, dy)),
        )


@cuda
def test_short_gqa_direct_and_persistent_grid_stride():
    m, x, kw = _case(2, 64, True)
    # 16 * 8 * 4 Q panels exceeds the SM count. Exercise shared-memory
    # reuse across consecutive panels in a persistent CTA.
    x = torch.randn(8192, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angle = torch.randn(len(x), 32, device=x.device)
    kw = {
        "sin": angle.sin(),
        "cos": angle.cos(),
        "cu_seqlens": torch.arange(17, device=x.device, dtype=torch.int32) * 512,
        "max_seqlen": 512,
    }
    args = m._arguments(x, **kw)
    key, _ = _plan_key(args)
    base = rtx.MXFP8AttentionPlan(key, 27)
    plan = base._replace(index=27 + CORE_STRIDE * (25 + BACKWARD_STRIDE * 27))
    dy = torch.randn_like(x)
    leaves = (x, *m.parameters())

    def step(choice):
        y = m(x, **kw, plan=choice)
        return (y, *torch.autograd.grad(y, leaves, dy))

    _check(step(plan), step(base))
    with torch.no_grad():
        key, _ = _plan_key(m._arguments(x, **kw))
        explicit = base._replace(signature=key, index=27 + CORE_STRIDE * 25)
        _check(
            (m(x, **kw, plan=explicit),),
            (m(x, **kw, plan=base._replace(signature=key)),),
        )
