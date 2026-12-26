"""Regression checks for matched state replays and split QKV weight gradients."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks import masked_gradient_roles as roles
from benchmarks import report_masked_gradient_roles as study
from benchmarks import report_masked_gradient_trace as trace


def test_norms_pool_squared_components():
    x = np.array([[9, 25, 16, 3, 5, 4], [16, 0, 16, 4, 0, 4]], dtype=float)
    combined = trace.combine(x, 0)
    np.testing.assert_array_equal(combined, [25, 25, 32, 4, 5, 4])
    ratio, relative, cosine = trace.ratios(combined)
    assert ratio == 1 and relative == pytest.approx(np.sqrt(32) / 5)
    assert cosine == pytest.approx(9 / 25)


def test_trajectory_and_counterfactual_are_distinct():
    m, x = trace.read(trace.DEFAULT, "muon", 741)
    names = list(m["pairs"])
    for k in ("backward", "propagation", "local"):
        assert not x[:, names.index(k), 0, :, :, 2].any()
    for k in ("trajectory", "full"):
        assert np.all(x[1:, names.index(k), 0, :, :, 2] > 0)
    assert (x[:, names.index("local"), 1, :, :, 2] > 0).any()


@pytest.mark.parametrize("module", [trace, study])
def test_rebuild(module, tmp_path):
    source = module.DEFAULT
    for f in source.glob("*.npz" if module is trace else "*.json"):
        (tmp_path / f.name).symlink_to(f.resolve())
    module.report(tmp_path)
    for f in [*source.glob("*.csv"), *source.glob("*.html")]:
        assert (tmp_path / f.name).read_bytes() == f.read_bytes()


@pytest.mark.parametrize("part", ["v", "qk", "all", "nn"])
def test_qkv_row_selection(part):
    w = torch.ones(12, 4, requires_grad=True)
    a, b = roles.Rows.apply(w, part)
    (grad,) = torch.autograd.grad((a, b), w, (2 * w, 3 * w))
    assert torch.equal(grad[:8], w[:8] * (3 if part in ("qk", "all") else 2))
    assert torch.equal(grad[8:], w[8:] * (3 if part in ("v", "all") else 2))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("compiled", [True, False])
def test_selected_v_and_qk_use_the_right_rows(compiled):
    args = SimpleNamespace(
        seed=741,
        plans=json.loads((roles.split.phase.ROOT / "d512" / "plans.json").read_bytes()),
    )

    def prepare(m):
        op = m.layers[0].self_attn.qkv_proj
        return (
            torch.compile(
                op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
            if compiled
            else op
        )

    with torch.cuda.stream(torch.cuda.Stream()):
        ops = [prepare(roles.train.build(args, k)) for k in ("publish", "mx")]
        for name in ("v", "qk"):
            args.grad = name
            ops.append(prepare(roles.build(args, "publish")))
        x = torch.randn(
            16, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        dy = torch.randn(16, 512, 1536, device="cuda", dtype=torch.bfloat16)
        rng = torch.cuda.get_rng_state()

        def call(op):
            torch.cuda.set_rng_state(rng)
            y = op(x)
            dx, dw = torch.autograd.grad(y, (x, op.weight), dy)
            return y, dx, dw, torch.cuda.get_rng_state()

        nv, mx, v, qk = map(call, ops)
        for trial in (v, qk):
            for i in (0, 1, 3):
                assert torch.equal(trial[i], nv[i])
        assert torch.equal(v[2][:1024], nv[2][:1024]) and torch.equal(
            v[2][1024:], mx[2][1024:]
        )
        assert torch.equal(qk[2][:1024], mx[2][:1024]) and torch.equal(
            qk[2][1024:], nv[2][1024:]
        )
