"""Wide-pack calibration, live offset mutation, and projection ownership."""

import pytest
import torch

import rtx
import rtx.optim
from rtx.autotune import attention_plans
from rtx.autotune.packed_profiles import histogram

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120")


def test_slot_permutation_preserves_pairs_and_frequency():
    a = [[0, 3, 5], [1, 7, 0]]
    assert histogram([a], paired=True) == histogram(
        [[row[::-1] for row in a]], paired=True
    )
    assert histogram([a], paired=True) != histogram([[a[0], a[1][::-1]]], paired=True)
    assert histogram([a, a], paired=True) != histogram([a], paired=True)
    assert histogram(a) == histogram([row[::-1] for row in reversed(a)])
    assert histogram([[2, 2, 4]]) != histogram([[1, 3, 4]])


def offsets(row):
    return torch.tensor([0, *row], device="cuda").cumsum(0, dtype=torch.int32)


@gpu
def test_training_cache_and_changed_offsets(tmp_path, monkeypatch):
    torch.manual_seed(123)
    samples = [[0, 127, 0, 257, 129] + [0] * 60, [0] * 60 + [1, 1, 510, 1, 0]]
    cu = offsets(samples[0])
    x = torch.randn(513, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    policy = rtx.AutotunePolicy(max_trials=2, max_seconds=90, calls_per_sample=1)
    r = rtx.BalancedRouter(
        512,
        32,
        top_k=4,
        device="cuda",
        routing_scope="sequence_sinkhorn_pooled",
        autotune="off",
    )
    with torch.no_grad():
        r.projection_weight.normal_(std=0.05)
    a = rtx.MXFP8Attention(
        512, 8, device="cuda", autotune="balanced", autotune_cache_dir=tmp_path
    )
    opt = rtx.optim.Muon(
        a, weight_storage="nvfp4", qkv_mode="head", lr=3e-4, autotune="off"
    )
    angle = torch.randn(513, 32, device="cuda")
    args = {"cu_seqlens": cu, "max_seqlen": 512, "sin": angle.sin(), "cos": angle.cos()}

    def tune(profiles):
        result = r.autotune_(
            x,
            cu_seqlens=cu,
            workload_samples=profiles,
            tuning_policy=policy,
            output_dir=tmp_path,
        )
        a.autotune_(x, workload_samples=profiles, tuning_policy=policy, **args)
        return result, next(iter(a._rtx_owned.plans.values()))

    original = tune(samples)

    def fail(*args, **kwargs):
        raise AssertionError("slot permutation missed the persisted winner")

    monkeypatch.setattr(attention_plans, "measure", fail)
    a._rtx_owned.plans.clear()
    r._pooled_plans.clear()
    assert tune([v[::-1] for v in samples]) == original
    with pytest.raises(ValueError, match="workload sample"):
        r.autotune_(x, cu_seqlens=cu, workload_samples=[[0] * 65])

    def f(x):
        y = a(x, **args)
        return y, r.transport(y, cu_seqlens=cu)

    fn = torch.compile(
        f, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):

        def step():
            y, z = fn(x)
            grads = torch.autograd.grad(
                z, (x, *a.parameters(), *r.parameters()), torch.ones_like(z)
            )
            return y, z, *grads

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            values = step()
        for row in samples:
            cu.copy_(offsets(row))
            graph.replay()
            assert all(bool(v.isfinite().all()) for v in values)
            expected = f(x)
            torch.testing.assert_close(values[0], expected[0], atol=0.002, rtol=0.01)
            torch.testing.assert_close(values[1], expected[1], atol=0.0001, rtol=0.0001)
        stream.synchronize()
    assert opt is not None


@gpu
@pytest.mark.parametrize("owned", [False, True])
def test_wide_cross_attention_training(owned, tmp_path):
    torch.manual_seed(115)
    a = rtx.MXFP8Attention(
        512,
        8,
        num_kv_heads=2,
        device="cuda",
        autotune="balanced" if owned else "off",
        autotune_cache_dir=tmp_path,
    )
    if owned:
        owner = rtx.optim.AdamW(a, weight_storage="nvfp4", lr=1e-4, autotune="off")
        assert owner is not None
    qlens = [31, 0, 127, 33] + [0] * 96
    klens = [1, 64, 63, 129] + [0] * 96
    x, mem = (
        torch.randn(
            sum(row), 512, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        for row in (qlens, klens)
    )
    q, k = (torch.randn(len(t), 32, device="cuda") for t in (x, mem))
    kw = {
        "sin": q.sin(),
        "cos": q.cos(),
        "sin_k": k.sin(),
        "cos_k": k.cos(),
        "cu_seqlens": offsets(qlens),
        "cu_seqlens_k": offsets(klens),
        "max_seqlen": 127,
        "max_seqlen_k": 129,
    }
    if owned:
        a.autotune_(
            x,
            mem,
            workload_samples=[(qlens, klens)],
            tuning_policy=rtx.AutotunePolicy(max_trials=2, max_seconds=90),
            **kw,
        )
        assert len(a._rtx_owned.plans) == 1
    y = a(x, mem, **kw)
    g = torch.autograd.grad(y, (x, mem, *a.parameters()), torch.randn_like(y))
    assert all(bool(t.isfinite().all()) for t in (y, *g))
    # Insert empty pairs ahead of all real slots instead of after them.
    kw.update(
        cu_seqlens=offsets([0] * 96 + qlens[:4]),
        cu_seqlens_k=offsets([0] * 96 + klens[:4]),
    )
    torch.testing.assert_close(y, a(x, mem, **kw), rtol=0, atol=0)
