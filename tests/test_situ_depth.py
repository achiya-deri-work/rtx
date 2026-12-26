"""Protect layer selection, single-forward recombination and depth study records."""

import json

import pytest
import torch

from benchmarks import report_situ_depth as report


def test_archive(tmp_path):
    for pattern in ("*.json", "*.npz"):
        for p in report.DEFAULT.glob(pattern):
            (tmp_path / p.name).symlink_to(p.resolve())
    report.report(tmp_path)
    for name in ("scores.csv", "trajectory.csv", "replay.csv", "timing.csv"):
        assert (tmp_path / name).read_bytes() == (report.DEFAULT / name).read_bytes()


def test_layers():
    from benchmarks import masked_situ_depth as study

    assert study.MODES == report.MODES and study.REPLAY == report.REPLAY
    assert study.TIMED == report.TIMED
    assert set(study.hashes()) == set(report.SOURCES)
    for name in (*study.MODES, *study.REPLAY, *study.TIMED[1:]):
        chosen = [i for i in range(6) if study.selection(name, i) != "nn"]
        expected = {"nn": [], "first": [0, 1], "last": [4, 5], "all": list(range(6))}[
            name.split("_")[-1]
        ]
        assert chosen == expected
    for name, i in (
        ("unknown_first", 0),
        ("nn", -1),
        ("mx_first", 6),
        ("near_middle", 2),
    ):
        with pytest.raises(ValueError):
            study.selection(name, i)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("compiled", [False, True])
def test_forks(compiled):
    from torch import nn

    from benchmarks import masked_situ_depth as study

    plan = json.loads((study.split.phase.ROOT / "d512" / "plans.json").read_bytes())[
        "situ"
    ]
    torch.manual_seed(741)
    layer = nn.Module()
    layer.gate_up_proj = nn.Linear(
        512, 2560, bias=False, device="cuda", dtype=torch.bfloat16
    )
    layer.down_proj = nn.Linear(
        1280, 512, bias=False, device="cuda", dtype=torch.bfloat16
    )
    g = layer.gate_up_proj.weight
    w = layer.down_proj.weight
    x = torch.randn(
        (16, 512, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x)
    state = torch.cuda.get_rng_state()

    def run(mode):
        net = study.train.Dense(layer, False, plan)
        if mode != "nn":
            net = study.Dense(net, False, plan)
            net.rule = mode
        if compiled:
            net = torch.compile(
                net, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
        torch.cuda.set_rng_state(state)
        y = net(x)
        grads = torch.autograd.grad(y, (x, g, w), dy)
        assert all(t.isfinite().all() for t in (y, *grads))
        return y, torch.cuda.get_rng_state(), *grads

    with torch._dynamo.config.patch(recompile_limit=32):
        nn_out, near, joint, save, both = [
            run(k) for k in ("nn", "near", "joint", "save", "both")
        ]
    assert not torch.equal(near[0], nn_out[0])
    assert torch.equal(save[0], nn_out[0]) and torch.equal(both[0], nn_out[0])
    assert torch.equal(near[1], nn_out[1])
    for i in range(4):
        assert torch.equal(near[i], joint[i])
    assert not torch.equal(near[-1], joint[-1])
    for i in range(1, 5):
        assert torch.equal(near[i], save[i])
        assert torch.equal(joint[i], both[i])


def test_draw_decomposition():
    import numpy as np

    from benchmarks import report_situ_draws as draws

    rng = np.random.default_rng(17)
    ref = rng.normal(size=(4, 1, 31))
    samples = rng.normal(size=(4, 8, 31))
    sq = np.square(samples - ref).sum(-1)
    avg_sq = np.square(samples.mean(1) - ref[:, 0]).sum(-1)
    total, noise, rest = draws.parts(sq, avg_sq)
    np.testing.assert_allclose(noise, samples.var(axis=1, ddof=1).sum(-1))
    np.testing.assert_allclose(rest, avg_sq - noise / 8)
    np.testing.assert_allclose(total, rest + noise)
    _, v, b = draws.parts(np.full((2, 8), 2.0), np.full(2, 2.0))
    np.testing.assert_array_equal(v, np.zeros(2))
    np.testing.assert_array_equal(b, np.full(2, 2.0))
    # A finite sample can underestimate the squared mean error. Do not clip it.
    assert draws.parts(np.ones(8), 0.0)[2] < 0
    with pytest.raises(ValueError):
        draws.parts(np.ones(1), 1.0)


def test_draw_archive(tmp_path):
    from benchmarks import report_situ_draws as draws
    from benchmarks import trace_situ_draws as study

    assert draws.COUNT == study.COUNT and draws.STEPS == study.STEPS
    for p in report.DEFAULT.glob("draws_*.npz"):
        (tmp_path / p.name).symlink_to(p.resolve())
    draws.report(tmp_path)
    for name in ("draws.csv", "noise.csv"):
        assert (tmp_path / name).read_bytes() == (report.DEFAULT / name).read_bytes()
