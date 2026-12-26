"""Test head and layer boundaries, direction and per-step scale before convergence evaluation."""

from unittest.mock import patch

import pytest
import torch

from benchmarks import tail_head_hybrid as b


def test_scoped_update():
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(48, 64, 512, generator=gen)
    x[24].zero_()
    g = torch.optim.Muon([x[0]]).param_groups[0]
    five = b.reference.ordinary(x, g)
    raw = b.reference.hybrid(x[24:], g)
    for mode in b.MODES:
        out, z = b.intervention(five, mode, g["ns_coefficients"])
        assert torch.equal(out[:24], five[:24])
        assert z.isfinite().all() and not out[24].any()
        if mode == "matched":
            assert z[-1] < 0.005
            torch.testing.assert_close(
                b.per_head_norm(out), b.per_head_norm(five), rtol=0.005, atol=0.0
            )
        else:
            assert out[24:].equal(raw)
    with pytest.raises(ValueError):
        b.intervention(five[:24], "raw", g["ns_coefficients"])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("mode", b.MODES)
def test_training_graph(mode):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        b.study.tail_grid.setup()
        with torch.cuda.stream(torch.cuda.Stream()):
            model = b.study.build("pre", 2, 713)
            base = [
                p.detach().float().clone().requires_grad_() for p in model.parameters()
            ]
            cand = [p.detach().clone().requires_grad_() for p in base]
            opt = b.h.heads(model, base)
            p = b.Policy(mode)
            trial = p.optimizer(model, cand)
            for u, v in zip(base, cand, strict=True):
                u.grad = torch.randn_like(u) * 0.0001
                v.grad = u.grad.clone()
            for i in range(4):
                opt.step()
                with patch.object(b.job.grouped, "orthogonalize", p.orthogonalize):
                    trial.step()
                for (name, _), u, v in zip(
                    model.named_parameters(), base, cand, strict=True
                ):
                    if name.endswith("layers.1.self_attn.qkv_proj.weight"):
                        assert not u.equal(v)
                    else:
                        assert u.equal(v), name
            assert p.audit()["steps"] == 4
            graph = torch.cuda.CUDAGraph()
            with (
                patch.object(b.job.grouped, "orthogonalize", p.orthogonalize),
                torch.cuda.graph(graph, stream=torch.cuda.current_stream()),
            ):
                trial.step()
            for _ in range(3):
                for u, v in zip(base, cand, strict=True):
                    v.grad.normal_(std=1e-4)
                    u.grad.copy_(v.grad)
                opt.step()
                graph.replay()
            z = p.audit()
            assert (
                z["steps"] == 7 and 0 < z["cosine"] < 1 and z["five_rms"] < z["raw_rms"]
            )
            if mode == "matched":
                assert z["max_shift"] < 0.005
            for (name, _), u, v in zip(
                model.named_parameters(), base, cand, strict=True
            ):
                if not name.endswith("layers.1.self_attn.qkv_proj.weight"):
                    assert u.equal(v), name
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced


def test_loss_differences_are_within_precision_then_across():
    from benchmarks.report_tail_head_hybrid import contrasts

    values = {
        "nv_five": 8,
        "nv_raw": 7,
        "nv_matched": 6,
        "mx_five": 5,
        "mx_raw": 3,
        "mx_matched": 4,
    }
    c = contrasts(values)
    assert c["nv_scale_effect"] == 1
    assert c["nv_matched_effect"] == -2
    assert c["nv_raw_effect"] == -1
    assert c["raw_interaction"] == 1
    assert c["matched_interaction"] == -1
    assert "five_gap" not in contrasts(
        {k: v for k, v in values.items() if k.startswith("nv")}
    )
    del values["mx_matched"]
    with pytest.raises(ValueError):
        contrasts(values)


def test_audit_rejects_mismatched_updates():
    ref = dict.fromkeys(
        (
            "seed",
            "init",
            "matrices",
            "tokens",
            "heldout",
            "board",
            "torch",
            "steps",
            "depth",
            "warm",
            "lr",
            "start",
            "sigma",
            "policy",
            "rng",
            "final",
            "name",
        ),
        "same",
    )
    ref["source"] = b.job.source()
    ref["records"] = [{"step": i, "common": 1} for i in range(0, 3001, 100)]
    z = {
        "steps": 3000,
        "cosine": 0.92,
        "five_rms": 0.18,
        "raw_rms": 0.20,
        "applied_rms": 0.18,
        "mean_shift": 1e-5,
        "max_shift": 2e-4,
    }
    r = {
        **ref,
        "mode": "matched",
        "audit": z,
        "final": "changed",
        "hybrid_source": b.source(),
    }
    b.validate(r, ref, "matched")
    for k, v in (
        ("steps", 2999),
        ("mean_shift", 0.001),
        ("max_shift", 0.01),
        ("cosine", 1.0),
    ):
        with pytest.raises(ValueError):
            b.validate({**r, "audit": {**z, k: v}}, ref, "matched")
    with pytest.raises(ValueError):
        b.validate({**r, "rng": "changed"}, ref, "matched")


def test_timed_paths_match_training():
    from benchmarks.profile_tail_head_hybrid import update

    g = torch.optim.Muon([torch.empty(64, 512)]).param_groups[0]
    x = torch.randn(384, 64, 512, generator=torch.Generator().manual_seed(111))
    five = update(x, g, mode="five")
    for mode in b.MODES:
        assert update(x, g, mode=mode).equal(
            b.intervention(five, mode, g["ns_coefficients"])[0]
        )
    for v in (x[:2], torch.randn(2, 64, 64), torch.randn(2, 128, 64)):
        y = update(v, g, mode="all")
        wide = v.shape[1] <= v.shape[2]
        expected = b.reference.hybrid(v if wide else v.mT, g)
        assert y.equal(expected if wide else expected.mT)
