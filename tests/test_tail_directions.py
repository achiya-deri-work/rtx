"""Check the actual forward products, dX, dW, common readout and random budget."""

import pytest
import torch

from benchmarks import tail_directions as d


def test_identity_and_precision():
    init = None
    ids = torch.tensor([[2, 3, 4]])
    with d.experiment(), d.study.recipe():
        for arm in ("nv_situ", "pre", *d.ARMS):
            m = d.job.tail.build(d.job.POLICIES[arm], 1, 713, device="cpu")
            d.study.common(m, True)
            y = m(ids)
            if init is None:
                init = y.detach()
            assert y.equal(init)
            d.study.common(m, False)
            layer = m.layers[0]
            assert layer.mlp.precision == "nv" and layer.mlp.mode == "fixed"
            if arm in d.ARMS:
                for p in (layer.self_attn.qkv_proj, layer.self_attn.out_proj):
                    assert not p.common and (p.fwd, p.bwd, p.reserve) == d.ARMS[arm]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_projection_directions():
    x = torch.randn(
        8, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    with d.experiment():
        models = {a: d.study.build(a, 1, 713) for a in ("nv_situ", "pre", *d.ARMS)}
    for attr, n in (("qkv_proj", 1536), ("out_proj", 512)):
        dy = torch.randn(8, 512, n, device=x.device, dtype=x.dtype)
        rng = torch.cuda.get_rng_state()

        def sample(arm, rng=rng, attr=attr, dy=dy):
            torch.cuda.set_rng_state(rng)
            p = getattr(models[arm].layers[0].self_attn, attr)
            y = p(x)
            dx, dw = torch.autograd.grad(y, (x, p.weight), dy)
            assert all(t.isfinite().all() for t in (y, dx, dw))
            return y.detach(), dx, dw, torch.cuda.get_rng_state()

        refs = {"nv": sample("pre"), "mx": sample("nv_situ")}
        for arm, (f, b, reserve) in d.ARMS.items():
            y, dx, dw, after = sample(arm)
            assert y.equal(refs[f][0])
            assert dx.equal(refs[b][1]) and dw.equal(refs[b][2])
            assert after.equal(refs["nv" if reserve else b][3])


def test_direction_effects_isolate_random_budget():
    from benchmarks.report_tail_directions import decompose

    scores = {
        "nv_situ": 1,
        "nv_fwd": 4,
        "nv_bwd": 6,
        "pre": 12,
        "sync_mx": 2,
        "sync_fwd": 7,
    }
    native = decompose(scores, False)
    aligned = decompose(scores, True)
    assert native["forward_mean"] == 4.5
    assert native["backward_mean"] == 6.5
    assert aligned["forward_mean"] == 5.5
    assert aligned["backward_mean"] == 4.5
    assert aligned["interaction"] == 1


def test_swaps_do_not_leak():
    from torch.nn import functional as F

    from benchmarks.tail_core_readout import readout

    orig = F.scaled_dot_product_attention
    with d.experiment(), torch.no_grad():
        m = d.study.build("sync_mx", 1, 715, device="meta").eval()
        a = m.layers[0].self_attn
        with pytest.raises(RuntimeError, match="probe"), readout(m, "nv", "mx", None):
            assert a.qkv_proj.fwd == a.out_proj.fwd == "nv"
            assert F.scaled_dot_product_attention is not orig
            raise RuntimeError("probe")
        assert F.scaled_dot_product_attention is orig
        assert a.qkv_proj.fwd == a.out_proj.fwd == "mx"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_core_and_vjp():
    from benchmarks import tail_core_readout as core
    from benchmarks import tail_local_vjp

    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with d.experiment(), torch.cuda.stream(stream):
            m = d.study.build("sync_fwd", 1, 715).eval()
            t = torch.randint(0, 256, (16, 8, 513), device="cuda")
            score = core.Score(t[:1].expand(3016, -1, -1))
            score.held = t
            params = d.job.digest(m.parameters())
            rng = torch.cuda.get_rng_state()
            values = score(m)
            assert values == score(m)
            assert len({v[0] for v in values.values()}) == 4
            rows = tail_local_vjp.evaluate(m, t)
            assert len(rows) == 20
            assert params == d.job.digest(m.parameters())
            assert rng.equal(torch.cuda.get_rng_state())
    finally:
        torch.use_deterministic_algorithms(previous)


def test_crossed_attention_and_complete_vjp():
    from benchmarks.report_tail_directions import attention_effects, vjp_metrics

    a = attention_effects({"mx_bf16": 1, "mx_mx": 2, "nv_bf16": 3, "nv_mx": 7})
    assert a["core_at_mx"] == 1
    assert a["core_at_nv"] == 4
    assert a["combined"] == 6
    assert a["interaction"] == 3
    with pytest.raises(ValueError, match="Incomplete"):
        next(vjp_metrics([]))


def test_only_final_output_backward_changes():
    from benchmarks import tail_final_output as last

    with last.experiment(), d.study.recipe():
        m = d.job.tail.build(d.job.POLICIES[last.ARM], 16, 713, device="meta")
        for i, block in enumerate(m.layers):
            assert block.mlp.precision == "nv"
            a = block.self_attn
            assert (
                type(a.qkv_proj) is d.job.tail.Linear and a.qkv_proj.precision == "nv"
            )
            if i < 15:
                assert (
                    type(a.out_proj) is d.job.tail.Linear
                    and a.out_proj.precision == "nv"
                )
            else:
                assert isinstance(a.out_proj, d.Direction)
                assert (a.out_proj.fwd, a.out_proj.bwd, a.out_proj.reserve) == (
                    "nv",
                    "mx",
                    True,
                )


def test_vjp_pooling_checks_all_pairs():
    from benchmarks.report_tail_directions import vjp_metrics

    axes = [("QKV", "dx"), ("O", "dx")] + [
        (p, s) for p in "QKVO" for s in ["dw", "dw_sum4"]
    ]
    rows = [
        {"layer": i, "part": p, "mode": m, "signal": s, "sums": [1, 4, 2, 1]}
        for p, s in axes
        for i in range(16)
        for m in ["mx", "nv"]
    ]
    pooled = list(vjp_metrics(rows))
    assert len(pooled) == 20 and all(
        v["relative_rms"] == 1 and v["gain"] == 2 for v in pooled
    )
    rows[0]["sums"][0] = 2
    with pytest.raises(ValueError, match="Different reference"):
        list(vjp_metrics(rows))


def test_rms_uses_last_block_attention_before_residual():
    from benchmarks.report_tail_output import stats

    obs = []
    for i in range(31):
        record = {
            "step": i * 100,
            "native": {"loss": 1.0, "accuracy": 0.2},
            "common": {"loss": 0.99, "accuracy": 0.3},
            "grad_norm": 1.0,
            "max_norm": 1.0,
            "clip_rate": 0.4,
        }
        record["rms_max"] = [[[i, 3], [0.1, 4], [0.2, 5]]] * 15 + [
            [[2 * i, 3], [0.7, 4], [0.8, 5]]
        ]
        obs.append(record)
    r = stats({"records": obs})
    assert r["attention_rms"] == 56
    assert r["earlier_attention_rms"] == 28
    assert r["mlp_rms"] == 0.7 and r["residual_rms"] == 0.8


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_aligned_stream_equal_to_original_with_projection_gradient_hooks():
    """Check that only the unused rounding budget changed at MXFP8 backward."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    def reserve(grad):
        torch.rand(grad.numel() // 8 + 256, device=grad.device, dtype=torch.float32)

    def hook(module, args, out):
        out.register_hook(reserve)

    try:
        with d.experiment():
            ids = torch.randint(0, 256, (8, 513), device="cuda")
            for original, sync in (("nv_situ", "sync_mx"), ("nv_fwd", "sync_fwd")):
                a = d.study.build(original, 2, 713)
                b = d.study.build(sync, 2, 713)
                for layer in a.layers:
                    for p in [layer.self_attn.qkv_proj, layer.self_attn.out_proj]:
                        p.register_forward_hook(hook)
                rng = torch.cuda.get_rng_state()
                reference = d.job.metrics(a, ids)[0]
                reference.backward()
                after = torch.cuda.get_rng_state()
                torch.cuda.set_rng_state(rng)
                candidate = d.job.metrics(b, ids)[0]
                candidate.backward()
                assert after.equal(torch.cuda.get_rng_state())
                assert candidate.equal(reference)
                for p, q in zip(a.parameters(), b.parameters(), strict=True):
                    assert p.grad.equal(q.grad)
    finally:
        torch.use_deterministic_algorithms(previous)
