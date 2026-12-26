"""Independent Torch Muon head updates and an isolated held-out step."""

from copy import deepcopy

import pytest
import torch

from benchmarks import tail_head_muon as h


def build(device):
    with h.d.experiment():
        model = h.study.build("sync_mx", 1, 713, device=device)
    masters = [t.detach().float().clone().requires_grad_() for t in model.parameters()]
    return model, masters, h.heads(model, masters)


def test_views():
    model, masters, opt = build("cpu")
    params = opt.muon.param_groups[0]["params"]
    assert len(params) == 28
    qkv = next(
        m
        for p, m in zip(model.parameters(), masters, strict=True)
        if p is model.layers[0].self_attn.qkv_proj.weight
    )
    expected = qkv.view(3, 8, 64, 512).flatten(0, 1)
    for p, v in zip([p for p in params if p.shape[0] == 64], expected, strict=True):
        assert p.data_ptr() == v.data_ptr() and p.shape == v.shape
    assert [len(v) for m, v in opt.slices] == [24, 1, 2, 1]
    model.layers[0].self_attn.num_heads = 4
    with pytest.raises(ValueError, match="eight"):
        h.heads(model, masters)


gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@pytest.fixture
def deterministic():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        h.study.tail_grid.setup()
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced


@gpu
def test_optimizer(deterministic):
    model, masters, opt = build("cuda")
    qkv = next(
        m
        for p, m in zip(model.parameters(), masters, strict=True)
        if p is model.layers[0].self_attn.qkv_proj.weight
    )
    ref = [v.clone() for v in qkv.detach().view(24, 64, 512)]
    torch_opt = torch.optim.Muon(
        ref,
        lr=3e-4,
        adjust_lr_fn="match_rms_adamw",
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        weight_decay=0.1,
    )
    for step in range(4):
        if step == 2:
            old = deepcopy(opt.muon.state_dict())
            opt.muon.load_state_dict(old)
        for m in masters:
            m.grad = torch.randn_like(m) * 0.001
        gs = qkv.grad.view(24, 64, 512)
        gs.mul_(torch.arange(24, device="cuda")[:, None, None])
        for v, g in zip(ref, gs, strict=True):
            v.grad = g.clone()
        opt.step()
        torch_opt.step()
        assert qkv.equal(torch.cat(ref))
        views = next(v for m, v in opt.slices if m is qkv)
        for v, w in zip(views, ref, strict=True):
            assert opt.muon.state[v]["momentum_buffer"].equal(
                torch_opt.state[w]["momentum_buffer"]
            )


@gpu
def test_probe(deterministic):
    model, masters, opt = build("cuda")
    for m in masters:
        m.grad = torch.randn_like(m) * 1e-5
    opt.step()
    t = torch.randint(0, 256, (8, 513), device="cuda")
    model.eval()
    before = h.job.digest(h.job.replay.state_tensors(model, masters, opt))
    rng = torch.cuda.get_rng_state()
    r = h.probe(model, opt, t)
    assert rng.equal(torch.cuda.get_rng_state())
    assert before == h.job.digest(h.job.replay.state_tensors(model, masters, opt))
    assert len(r["rows"]) == 24 and 0 < r["clip"] <= 1
    assert all(z["head_nv_error"] > 0 for z in r["rows"])


def test_paired_interaction():
    from benchmarks.report_tail_head_muon import aggregate_effects, contrast

    row = contrast({"whole_mx": 1, "whole_nv": 4, "head_mx": 3, "head_nv": 5})
    assert row == {
        "whole_gap": 3,
        "head_gap": 2,
        "interaction": -1,
        "split_mx": 2,
        "split_nv": 1,
    }
    rows = [{"seed": s, "step": 3000, "metric": "loss", **row} for s in h.study.SEEDS]
    assert all(
        r["hi"] == r["lo"] == row[r["contrast"]] for r in aggregate_effects(rows)
    )
    with pytest.raises(ValueError, match="seeds"):
        list(aggregate_effects(rows[1:] + rows[1:2]))


def test_head_dispersion():
    from benchmarks.report_tail_head_muon import per_block

    rows = [
        {"block": 1, "head": i, "part": "Q", "head_rms": 1 + i % 2, "moment_norm": 2}
        for i in range(8)
    ]
    (v,) = per_block(rows)
    assert v["head_rms_cv"] == pytest.approx(1 / 3)
    assert v["moment_norm_cv"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        list(per_block(rows[:7]))


def test_hybrid_orthogonalization():
    from benchmarks import tail_head_reference as r

    group = torch.optim.Muon(
        [torch.empty(2, 4)], adjust_lr_fn="match_rms_adamw"
    ).param_groups[0]
    x = torch.randn((3, 16, 32), generator=torch.Generator().manual_seed(713))
    expected = []
    for v in x.bfloat16():
        v = v / v.norm()
        for i in range(10):
            a, b, c = group["ns_coefficients"] if i < 8 else (2.0, -1.5, 0.5)
            g = v @ v.T
            d = torch.addmm(g, g, g, beta=b, alpha=c)
            v = torch.addmm(v, d, v, beta=a)
        expected.append(v)
    assert r.hybrid(x, group).equal(torch.stack(expected))
    assert group["ns_steps"] == 5
    with pytest.raises(ValueError):
        r.hybrid(x.mT, group)


def test_full_precision_contrast():
    from benchmarks.report_tail_head_muon import contrast

    v = contrast(
        {
            "mx": 1,
            "whole_mx": 2,
            "whole_nv": 6,
            "head_mx": 3,
            "head_nv": 4,
            "head_full_mx": 0,
        }
    )
    assert v["whole_full_gap"] == 5 and v["head_full_gap"] == 4
    assert v["full_interaction"] == -1 and v["interaction"] == -3


@pytest.mark.parametrize("rows", [64, 512])
def test_hypothetical_direction_includes_nesterov_and_rms_factor(rows):
    gen = torch.Generator().manual_seed(711)
    grad = torch.randn(512, 512, generator=gen)
    moment = torch.randn(512, 512, generator=gen)
    params = [torch.zeros_like(x) for x in grad.split(rows)]
    opt = torch.optim.Muon(
        params,
        lr=1.0,
        adjust_lr_fn="match_rms_adamw",
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        weight_decay=0.0,
    )
    for p, g, m in zip(params, grad.split(rows), moment.split(rows), strict=True):
        p.grad = g.clone()
        opt.state[p]["momentum_buffer"] = m.clone()
    opt.step()
    d = h.diagnostic_update(grad, moment, opt.param_groups[0], rows)
    assert torch.equal(d.view(512, 512), -torch.cat(params))


def test_hybrid_probe_only():
    from benchmarks import tail_head_reference as r

    group = torch.optim.Muon(
        [torch.empty(2, 4)], adjust_lr_fn="match_rms_adamw"
    ).param_groups[0]
    g = torch.Generator().manual_seed(15)
    grad = torch.randn(512, 512, generator=g)
    moment = torch.randn(512, 512, generator=g)
    modes = {a: grad for a in ("bf16", "mx", "nv")}
    data = r.compare(modes, moment, group)
    assert len(data) == 8
    assert r.ordinary is h.job.grouped.orthogonalize
    for t in data:
        assert t["hybrid_head_nv_error"] == t["head_nv_error"] == 0
        assert abs(t["hybrid_head_rms"] - 0.2) < 0.003
        assert t["hybrid_head_rms"] != t["head_rms"]


def test_rank_inputs_exclude_target_only_token():
    from hashlib import sha256

    import numpy as np

    from benchmarks.tail_head_rank import stats

    x = np.zeros((8, 513), dtype=np.int64)
    x[:, 0] = 256
    x[:, -1] = 255
    r = stats(x, "heldout", sha256(x.tobytes()).hexdigest())
    assert r["first"] == 2 and r["distinct_overall"] == 2
    with pytest.raises(ValueError, match="Different token"):
        stats(x, "heldout", "mismatch")
