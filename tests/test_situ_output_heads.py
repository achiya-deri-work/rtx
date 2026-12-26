"""Check head boundaries and the master, momentum and BF16 changes for O."""

import math

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_output_heads as heads


@pytest.mark.parametrize("d", (768, 1024))
def test_columns(d):
    x = torch.arange(d * d).reshape(d, d)
    y = heads.columns(x)
    assert y.shape == (d // 64, d, 64)
    assert y.stride() == (64, d, 1)
    for i, z in enumerate(y):
        assert z.data_ptr() == x[:, 64 * i : 64 * i + 64].data_ptr()
        assert torch.equal(z, x[:, 64 * i : 64 * i + 64])
    for bad in (x.mT, x[:512], x.repeat(3, 1)):
        with pytest.raises(ValueError):
            heads.columns(bad)


@pytest.fixture
def training_math():
    # As in the E128 trainer, avoid BF16 partials while forming each Gram.
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


@gpu
@pytest.mark.parametrize("d", (768, 1024))
@torch.no_grad()
def test_against_independent_muon(d, training_math):
    g = torch.Generator(device="cuda").manual_seed(481)
    m = torch.randn(d, d, device="cuda", generator=g) * 0.02
    p = m.bfloat16()
    b = torch.zeros_like(m)
    refs = [x.contiguous() for x in m.split(64, dim=1)]
    opt = torch.optim.Muon(
        refs,
        lr=3e-4,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.1,
        adjust_lr_fn="match_rms_adamw",
        ns_steps=5,
    )
    rates = m.new_tensor([1 - 3e-5, -3e-4 * 0.2 * math.sqrt(d)])
    plan = heads.dense.groups([(p, m, b, d)], d)
    clip = m.new_tensor(1.0)
    p.grad = torch.zeros_like(p)

    def run():
        heads.grouped(plan, clip, rates)

    for i, scale in enumerate((0.0, 1e-5, 0.01, 0.09)):
        p.grad.copy_(torch.randn(d, d, generator=g, device="cuda") * scale)
        p.grad[:, :64].zero_()
        clip.fill_(1.0 if i < 2 else 0.217)
        for r, grad in zip(refs, p.grad.split(64, dim=1), strict=True):
            r.grad = grad.float() * clip
        opt.step()
        if i == 2:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
        if i >= 2:
            graph.replay()
        else:
            run()
        expected = torch.cat(refs, dim=1)
        assert torch.equal(
            torch.cat([opt.state[r]["momentum_buffer"] for r in refs], dim=1), b
        )
        assert torch.equal(expected, m), (
            i,
            (m != expected).sum(),
            (m - expected).abs().max(),
        )
        assert torch.equal(expected.bfloat16(), p)


def test_solver_rejects_reduced_precision():
    prev = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        with pytest.raises(ValueError, match="full-precision"):
            heads.solve(torch.empty((768, 768), device="meta"))
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev


def test_matching_first_update():
    from benchmarks.train_situ_output_heads import check_history

    left = [[1, 0, 1], [1, 0, 2]]
    ctrl = {"history": left}
    check_history(left, ctrl, False)
    check_history([left[0], [1, 0, 3]], ctrl, True)
    with pytest.raises(AssertionError):
        check_history(left, ctrl, True)
    with pytest.raises(AssertionError):
        check_history([[0, 0, 1], [1, 0, 3]], ctrl, True)
    with pytest.raises(AssertionError):
        check_history([left[0], [1, 0, 3]], ctrl, False)


def test_change_in_gap_and_paired_seed_uncertainty():
    from benchmarks import report_situ_output_heads as audit

    def cell(seed, loss, acc):
        row = {"native": [loss, acc], "bf16": [loss + 0.002, acc + 0.01]}
        return {"seed": seed, "fixed": [row] * 30}

    observations = []
    for seed in audit.metric.SEEDS:
        shift = (seed - 712) * 0.001
        whole = {"nv": cell(seed, 0.62, 0.7), "mx": cell(seed, 0.6, 0.71)}
        split = {"nv": cell(seed, 0.614 + shift, 0.708), "mx": cell(seed, 0.599, 0.714)}
        observations.extend(audit.effects(whole, split))
    values = list(audit.aggregate(observations))
    assert len(values) == 16
    for v in values:
        assert v["interaction_wins"] == 3
        if v["metric"] == "loss":
            assert v["interaction"] == pytest.approx(-0.005)
            assert v["nv_effect"] == pytest.approx(-0.006)
            assert v["interaction_low"] == pytest.approx(
                -0.005 - 0.001 * 4.302653 / math.sqrt(3)
            )
        else:
            assert v["interaction"] == pytest.approx(0.4)
    with pytest.raises(AssertionError):
        list(audit.aggregate(observations[:-1]))


def test_unchanged_controls_and_changed_head_histories():
    from benchmarks import report_situ_output_heads as report

    for seed, split in ((711, True), (712, False)):
        base = {
            key: report.load(report.job.data.reference("muon", key, seed))
            for key in report.KEYS
        }
        records = report.pair(report.job.ROOT, seed, split, base)
        nv = records["nv"]
        for obj, key, wrong in (
            (nv["history"][0], 2, 0.5),
            (nv["counts"], "o", 3),
            (nv["fixed"][-1], "ms", 0.1),
            (nv["budget"][-1], "refstep", 2500),
            (nv, "split", not split),
        ):
            prior = obj[key]
            obj[key] = wrong
            with pytest.raises(AssertionError):
                report.audit(nv, base["nv"], "nv", split)
            obj[key] = prior
        nv["budget"][0]["ms"] *= 1.05
        with pytest.raises(AssertionError):
            report.metric.match(records["mx"], nv)
