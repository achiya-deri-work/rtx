"""Recreate SiTU local derivatives, controlled propagation and validation results."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks import report_gradient_paths as report


def test_symmetric_shares():
    # 10 units attributable to M, 6 to O, 2 to QKV. The joint change
    # for M and QKV contributes 4 more, split 2 to each.
    costs = np.array([23, 13, 17, 7, 21, 7, 15, 1], dtype=float)
    np.testing.assert_allclose(report.shapley(costs), [12, 6, 4])
    np.testing.assert_allclose(report.shapley(np.ones((3, 8))), np.zeros((3, 3)))


def test_product_identity():
    from benchmarks.trace_situ_chain import split_product

    rng = torch.Generator().manual_seed(533)
    a, aq = torch.randn(2, 77, 3, dtype=torch.double, generator=rng)
    b, bq = torch.randn(2, 3, 5, dtype=torch.double, generator=rng)
    one, two = split_product(a, b, aq, bq)
    torch.testing.assert_close(one + two, aq @ bq - a @ b)
    reverse = split_product(aq, bq, a, b)
    torch.testing.assert_close(reverse[0], -one)
    torch.testing.assert_close(reverse[1], -two)


def test_activation_derivative():
    from benchmarks.trace_situ_chain import jac
    from rtx.models.decoder import situ_glu

    g, u = (
        torch.linspace(-60, 60, 2048).view(16, 128).roll(i).requires_grad_()
        for i in (0, 157)
    )
    actual = torch.cat(torch.autograd.grad(situ_glu(g, u).sum(), (g, u)), 1)
    torch.testing.assert_close(jac((g, u)), actual, rtol=3e-5, atol=4e-6)


def test_archive(tmp_path):
    for ext in ("json", "npz"):
        for path in report.DEFAULT.glob(f"*.{ext}"):
            (tmp_path / path.name).symlink_to(path.resolve())
    (tmp_path / "pre").symlink_to(
        (report.DEFAULT / "pre").resolve(), target_is_directory=True
    )
    report.report(tmp_path)
    assert (tmp_path / "pre.csv").read_bytes() == (
        report.DEFAULT / "pre.csv"
    ).read_bytes()
    for name in ("scores", "chain", "components", "propagation", "projections"):
        path = report.DEFAULT / f"{name}.csv"
        assert path.read_bytes() == (tmp_path / path.name).read_bytes()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("compiled", [False, True])
def test_situ_forks(compiled):
    from benchmarks import masked_gradient_paths as paths

    train = paths.train
    plan = json.loads((paths.split.phase.ROOT / "d512" / "plans.json").read_bytes())[
        "situ"
    ]
    torch.manual_seed(741)

    def make(a, b, std):
        return (
            torch.randn(a, b, device="cuda", dtype=torch.bfloat16) * std
        ).requires_grad_()

    x, g, w = (
        make(8192, 512, 1).view(16, 512, 512),
        make(2560, 512, 0.02),
        make(512, 1280, 0.02),
    )
    dy = torch.randn_like(x)
    holder = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=g),
        down_proj=SimpleNamespace(weight=w),
        plan=plan["mx"],
    )
    mod = paths.SiTU(holder, plan["nv"], False, True)

    def call(op):
        if compiled:
            op = torch.compile(
                op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
        torch.cuda.manual_seed(321)
        y = op(x)
        grads = torch.autograd.grad(y, (x, g, w), dy)
        return y, grads, torch.cuda.get_rng_state()

    nv, ng, rng = call(
        lambda x: train.situ_eden(x, g, w, schedule=mod.nv, rotation_size=16)
    )
    _, mg, _ = call(
        lambda x: train.saved_situ(x.flatten(0, 1), g, w, **mod.mx).view_as(x)
    )
    assert all(not torch.equal(a, b) for a, b in zip(ng, mg, strict=True))
    for choice in [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, False),
    ]:
        mod.use_x, mod.use_gate, mod.use_down = choice
        y, grads, state = call(mod)
        assert torch.equal(y, nv) and torch.equal(rng, state)
        for i, mx in enumerate(choice):
            assert torch.equal(grads[i], mg[i] if mx else ng[i])


def test_replacement_layout():
    from benchmarks.masked_pre_derivative import replacement

    rng = torch.Generator().manual_seed(75)
    x = torch.randn(32, 16, generator=rng, dtype=torch.bfloat16)
    g = torch.randn(48, 16, generator=rng, dtype=torch.bfloat16)
    y = replacement(x, g)
    expected = torch.nn.functional.linear(x, g)
    # Use the independent paired tile indexing formula from the CUDA reader.
    rows = torch.arange(32)[:, None]
    cols = torch.arange(24)[None, :]
    idx = (rows // 8 * 24 * 8 + cols // 8 * 64 + rows % 8 * 8 + cols % 8) * 2
    assert torch.equal(y.flatten()[idx], expected[:, :24])
    assert torch.equal(y.flatten()[idx + 1], expected[:, 24:])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("compiled", [False, True])
def test_replacement_gradients(compiled):
    from benchmarks import masked_pre_derivative as study

    cfg = json.loads((study.split.phase.ROOT / "d512" / "plans.json").read_bytes())
    plan = study.train.SiTUSchedule(**cfg["situ"]["nv"])
    torch.manual_seed(11)

    def make(m, n, std):
        return (
            torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * std
        ).requires_grad_()

    x, g, w = make(8192, 512, 1), make(2560, 512, 0.02), make(512, 1280, 0.02)
    dy = torch.randn_like(x)

    def run(k):
        def op(x, g, w):
            return study.situ(x, g, w, plan, k)

        if compiled:
            op = torch.compile(
                op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
        torch.cuda.manual_seed(441)
        y = op(x, g, w)
        grads = torch.autograd.grad(y, (x, g, w), dy)
        return y, torch.cuda.get_rng_state(), grads

    ref, rng, ng = run("nn")
    actual, state, ag = run("pre")
    assert torch.equal(ref, actual) and torch.equal(state, rng)
    assert torch.equal(ng[2], ag[2])
    assert all(t.isfinite().all() for t in ag)
    for i in (0, 1):
        assert not torch.equal(ng[i], ag[i])
