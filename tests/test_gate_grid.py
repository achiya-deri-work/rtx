"""Verify D512 neighboring E4M3 codes, gain isolation, and archived evidence."""

import json

import pytest
import torch

from benchmarks import report_gate_grid as audit

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_archive(tmp_path):
    for path in audit.DEFAULT.glob("*.json"):
        (tmp_path / path.name).symlink_to(path.resolve())
    audit.report(tmp_path)
    for name in ("samples", "grid", "norms", "scores", "timings"):
        p = audit.DEFAULT / f"{name}.csv"
        assert p.read_bytes() == (tmp_path / p.name).read_bytes()


def test_grid_ids():
    from benchmarks import masked_gate_grid as study
    from benchmarks import screen_gate_grid as probe

    assert tuple(probe.CASES) == audit.VARIANTS
    assert study.MODES == audit.MODES
    assert set(study.hashes()) == set(audit.SOURCES)
    assert study.src.Grid("linear_gu_row", True, "near") != study.src.Grid(
        "linear_gu_row", True, "native"
    )


def unroll(s):
    m, blocks = s.shape
    return (
        s.float()
        .view(m // 128, blocks // 8, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(m, blocks)
    )


@gpu
@pytest.mark.parametrize("weight", [False, True])
def test_nearest_residual(weight):
    from benchmarks import dense_gate_grid as src
    from benchmarks.measure_down_operands import decode

    torch.manual_seed(6124)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    x[:4].zero_()
    x[4].fill_(512)
    r = torch.ones(256, device="cuda")
    if not weight:
        r.uniform_(0.5, 1.5)
    outer = x.new_full((1,), 1 / 128, dtype=torch.float32)
    v = x.float() / r[:, None]
    if weight:
        v = v.view(2, 128, -1).transpose(0, 1).reshape(x.shape)
    v = v.view(256, 32, 16)
    peak = v.abs().amax(-1)
    lattice = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    scales = []
    losses = []
    for divisor, offset in src.GRIDS["near"]:
        raw = (peak / (outer * divisor)).clamp(1 / 64, 448).to(torch.float8_e4m3fn)
        code = (raw.view(torch.uint8).int() + offset).clamp(8, 126).byte()
        scale = code.view(torch.float8_e4m3fn).float()
        scales.append(scale)
        # Independent enumeration of all eight possible absolute FP4 values.
        residual = (
            (v.abs().unsqueeze(-1) - (scale * outer)[:, :, None, None] * lattice)
            .abs()
            .amin(-1)
        )
        losses.append(residual.square().sum(-1))
    q, s = src.pack(x, outer, r, weight, "near")
    assert (torch.stack(scales) == unroll(s)).any(0).all()
    actual = (decode(q, s, outer).view_as(v) - v).square().sum(-1)
    torch.testing.assert_close(
        actual, torch.stack(losses).amin(0), atol=1e-7, rtol=2e-5
    )
    control = src.pack(x, outer, r, weight, "native")
    expected = src.eden._prepare(
        x, [outer, r], "linear_gu_row" if weight else "linear_native_row"
    )
    for a, b in zip(control, expected, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    with pytest.raises(ValueError):
        src.pack(x, outer, r, weight, "bad")


@gpu
def test_gain_preserves_pack_factors():
    from benchmarks import masked_gate_grid as study

    torch.manual_seed(777)
    x, g, w = [
        torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        for m, n in ((8192, 512), (2560, 512), (512, 1280))
    ]
    for compiled in (False, True):
        native = study.eden._peaks(x, g, w, 0.5, compiled)
        for key, gain in study.GAIN.items():
            r, ones, f = study.peaks(x, g, w, compiled, key)
            for a, b in zip((r, ones, f[:4]), native, strict=True):
                assert torch.equal(a, b)
            assert torch.equal(f[4], f[0] * gain) and torch.equal(f[5], f[1])


@gpu
@pytest.mark.parametrize("compiled", [False, True])
def test_interventions(compiled):
    from benchmarks import masked_gate_grid as study

    plan = study.train.SiTUSchedule(
        **json.loads((study.split.phase.ROOT / "d512" / "plans.json").read_bytes())[
            "situ"
        ]["nv"]
    )
    torch.manual_seed(23)

    def make(m, k, std):
        return (
            torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * std
        ).requires_grad_()

    x, g, w = make(8192, 512, 1.0), make(2560, 512, 0.02), make(512, 1280, 0.02)
    dy = torch.randn_like(x)

    def run(name):
        def op(x, g, w):
            return study.situ(x, g, w, plan, name)

        if compiled:
            op = torch.compile(
                op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
        torch.cuda.manual_seed(423)
        y = op(x, g, w)
        grads = torch.autograd.grad(y, (x, g, w), dy)
        assert all(t.isfinite().all() for t in (y, *grads))
        return y, torch.cuda.get_rng_state(), *grads

    with torch._dynamo.config.patch(recompile_limit=32):
        c = run("control")
        baseline = run("nn")
        for a, b in zip(c, baseline, strict=True):
            assert torch.equal(a, b)
        near, pre, value = map(run, ("near", "near_pre", "near_value"))
        assert not torch.equal(near[0], c[0]) and torch.equal(near[0], value[0])
        assert torch.equal(near[1], c[1])
        for a, b in zip(value[1:], c[1:], strict=True):
            assert torch.equal(a, b)
        for i in (0, 1, 4):
            assert torch.equal(c[i], pre[i])
        for i in (2, 3):
            assert not torch.equal(c[i], pre[i])
