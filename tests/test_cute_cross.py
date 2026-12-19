"""Independent packed streams, projected and post-RoPE CuTe attention."""

import pytest
import torch

import rtx
from rtx._qk_mxfp8_schedule import PLANS
from rtx.self_attention import _plan_choices, _plan_key
from tests.test_mxfp8_cross_attention import _cross
from tests.test_mxfp8_self_attention import _check, cuda


@cuda
@pytest.mark.parametrize("d,hk,causal", [(64, 8, False), (64, 2, True), (128, 2, False), (128, 8, True)])
def test_cross_plans(d, hk, causal):
    m, x, memory, kw = _cross([31, 127, 0, 343, 22], [173, 2, 126, 0, 284], d, hk, causal)
    args = m._arguments(x, memory, **kw)
    signature, mask = _plan_key(args)
    dy = torch.randn_like(x)

    def run(i):
        plan = rtx.MXFP8AttentionPlan(signature, i)
        out = m(x, memory, **kw, plan=plan)
        return out, *torch.autograd.grad(out, (x, memory, *m.parameters()), dy)

    ref = run(0)
    choices = [i for i in _plan_choices(args, mask) if PLANS[i].cute]
    assert len(choices) >= 2
    for i in choices:
        _check(run(i), ref)


@cuda
@pytest.mark.parametrize(
    "hq,hk",
    [
        (4, 1),
        (4, 4),
        (8, 4),
        (12, 3),
        (12, 4),
        (12, 12),
        (16, 4),
        (16, 16),
        (24, 6),
        (24, 24),
        (32, 8),
        (32, 32),
    ],
)
@pytest.mark.parametrize("d,cross,causal", [(64, False, False), (128, True, True)])
def test_raw_heads(hq, hk, d, cross, causal):
    """Independent oracle using eight-head Triton tiles and autograd KV reductions."""
    import math

    from rtx._mxfp8_flash_attention import panels

    torch.manual_seed(42)
    a = torch.tensor([0, 31, 158, 158, 201, 203], device="cuda", dtype=torch.int32)
    b = a.new_tensor([0, 73, 75, 137, 137, 229]) if cross else a
    tk = 229 if cross else 203
    q, k, v = [
        torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for t, h in [(203, hq), (tk, hk), (tk, hk)]
    ]
    dy = torch.randn_like(q)
    kw = {"cu_seqlens_q": a, "max_seqlen_q": 127, "causal": causal}
    if cross:
        kw.update(cu_seqlens_k=b, max_seqlen_k=92)

    def run(out):
        return (out, *torch.autograd.grad(out, (q, k, v), dy))

    got = run(rtx.mxfp8_flash_attention(q, k, v, **kw))
    # Each chunk holds one K and V per query. Zero upstream gradient on
    # the extra queries in the final tile leaves all real heads unchanged.
    index = torch.arange((hq + 7) // 8 * 8, device="cuda") % hq
    tensors = [x.index_select(1, index if x is q else index // (hq // hk)) for x in (q, k, v)]
    pieces = [
        panels(
            *(x[:, i : i + 8].contiguous() for x in tensors),
            a,
            b,
            127,
            92 if cross else 127,
            causal,
            1 / math.sqrt(d),
        )
        for i in range(0, hq, 8)
    ]
    ref = run(torch.cat(pieces, dim=1)[:, :hq])
    for x, y in zip(got, ref):
        assert (x.float() - y.float()).norm() / y.float().norm() < 0.006


@cuda
@pytest.mark.parametrize("hq,hk,d", [(4, 4, 64), (12, 3, 64), (16, 4, 128), (24, 8, 64), (32, 32, 128)])
def test_projected_heads(hq, hk, d):
    from tests.test_mxfp8_cross_attention import _reference

    qs, ks = [0, 63, 129, 1, 71, 34], [17, 0, 33, 128, 193, 11]
    m, x, memory, kw = _cross(qs, ks, d, hk, hk != hq, num_heads=hq)
    args = m._arguments(x, memory, **kw)
    key, mask = _plan_key(args)
    leaves = (x, memory, *m.parameters())
    dy = torch.randn_like(x)

    def grads(y):
        return (y, *torch.autograd.grad(y, leaves, dy.to(y.dtype)))

    ref = grads(_reference(m, x, memory, kw, qs, ks))
    actual = grads(m(x, memory, **kw))
    for a, b, tol in zip(actual, ref, (0.10, 0.14, 0.14, 0.20, 0.30, 0.14, 0.14, 0.14, 0.14), strict=True):
        _check((a,), (b,), tol)
    choices = _plan_choices(args, mask)
    assert choices[0] == 0 and any(PLANS[i].combined for i in choices)
    for i in choices[1:]:
        assert PLANS[i].cute
        _check(grads(m(x, memory, plan=rtx.MXFP8AttentionPlan(key, i), **kw)), actual)


@cuda
def test_independent_tuner(tmp_path):
    from rtx.autotune import tune_mxfp8_flash_attention

    cu = torch.tensor([0, 25, 96], device="cuda", dtype=torch.int32)
    kv = cu.new_tensor([0, 92, 128])
    q, k, v = [
        torch.randn(t, h, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for t, h in [(96, 12), (128, 3), (128, 3)]
    ]
    kw = {"cu_seqlens_q": cu, "max_seqlen_q": 96, "cu_seqlens_k": kv, "max_seqlen_k": 96, "causal": True}
    samples = [([25, 71], [92, 36]), ([53, 43], [60, 68])]

    def tune(cache_only=False):
        return tune_mxfp8_flash_attention(
            q,
            k,
            v,
            **kw,
            workload_samples=samples,
            cache_only=cache_only,
            tuning_policy=rtx.AutotunePolicy.preset("quick", max_trials=3),
            autotune_cache_dir=tmp_path,
        )

    plan = tune()
    assert tune(True) == plan

    def run(q, k, v, a, b):
        return rtx.mxfp8_flash_attention(q, k, v, **dict(kw, cu_seqlens_q=a, cu_seqlens_k=b), plan=plan)

    fn = torch.compile(run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    dy = torch.randn_like(q)

    def grads(y):
        return (y, *torch.autograd.grad(y, (q, k, v), dy))

    for a, b in ((cu, kv), (cu.new_tensor([0, 53, 96]), cu.new_tensor([0, 60, 128]))):
        _check(grads(fn(q, k, v, a, b)), grads(run(q, k, v, a, b)))
    with pytest.raises(ValueError, match="plan"):
        rtx.mxfp8_flash_attention(q, k, v, **dict(kw, max_seqlen_k=98), plan=plan)


@cuda
@pytest.mark.parametrize("hq,hk", [(4, 1), (12, 12), (24, 6), (32, 4)])
def test_projected_self_heads(hq, hk):
    from tests.test_mxfp8_self_attention import _case

    m, x, kw = _case(hk, 64, True, num_heads=hq)
    # Keep the residual as its own leaf so Inductor cannot reassociate
    # dX + dResidual as addmm in only one arm. Check both gradients.
    residual = x.detach().clone().requires_grad_()
    key, mask = _plan_key(m._arguments(x, **kw), residual=residual)
    choices = _plan_choices(m._arguments(x, **kw), mask)
    i = next(i for i in choices if PLANS[i].combined)
    plan = rtx.MXFP8AttentionPlan(key, i)
    dy = torch.randn_like(x)

    def run(x, cu):
        return m(x, **dict(kw, cu_seqlens=cu), residual=residual, plan=plan)

    fn = (
        torch.compile(run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        if hq == 12
        else run
    )

    def grads(y):
        return (y, *torch.autograd.grad(y, (x, residual, *m.parameters()), dy))

    for cu in (kw["cu_seqlens"], kw["cu_seqlens"].new_tensor([0, 65, 77, 145, 256])):
        _check(grads(fn(x, cu)), grads(m(x, **dict(kw, cu_seqlens=cu), residual=residual)))


@cuda
def test_legacy_cross_default_and_native_replay(tmp_path):
    from rtx import _mxfp8_cute as mx
    from rtx.autotune import tune_mxfp8_flash_attention

    cu = torch.tensor([0, 31, 95, 96], device="cuda", dtype=torch.int32)
    kv = cu.new_tensor([0, 128, 128, 187])
    q, k, v = [
        torch.randn(t, h, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for t, h in [(96, 8), (187, 2), (187, 2)]
    ]
    kw = {"cu_seqlens_q": cu, "max_seqlen_q": 64, "cu_seqlens_k": kv, "max_seqlen_k": 128, "causal": True}
    plan = tune_mxfp8_flash_attention(q, k, v, **kw, cache_only=True, autotune_cache_dir=tmp_path)
    assert plan.schedule == mx.CONTROL
    native = plan._replace(schedule=tuple(mx.native_plan(64, False, hk=2, causal=True)))
    dy = torch.randn_like(q)

    def run(p):
        y = rtx.mxfp8_flash_attention(q, k, v, **kw, plan=p)
        return (y, *torch.autograd.grad(y, (q, k, v), dy))

    from rtx.autotune.attention_plans import _capture

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph, got = _capture(run, native, 3)
        for a, b in (([0, 31, 95, 96], [0, 128, 128, 187]), ([0, 32, 32, 96], [0, 71, 177, 187])):
            cu.copy_(cu.new_tensor(a))
            kv.copy_(kv.new_tensor(b))
            graph.replay()
            _check(got, run(plan))
    torch.cuda.current_stream().wait_stream(stream)
