"""Check the O backward decoder, mean constraint and matched-state summaries."""

import csv

import pytest
import torch

from benchmarks import report_out_operands as report
from benchmarks import trace_out_mean as study

source = study.source


def test_decode():
    rows, cols = 256, 16
    codes = torch.arange(16, dtype=torch.uint8).repeat(rows * cols, 1)
    q = (codes[:, ::2] | (codes[:, 1::2] << 4)).reshape(rows, -1)
    scales = torch.arange(1, rows * cols + 1, dtype=torch.float32).view(rows, cols)
    # Build physical offsets independently from the tensor permutation.
    i, j = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    at = (
        (i // 128 * (cols // 8) + j // 8) * 1024
        + (j % 8 // 4) * 512
        + (i % 32) * 16
        + (i % 128 // 32) * 4
        + j % 4
    )
    s = torch.empty_like(scales)
    s.flatten()[at] = scales
    expected = torch.tensor(
        [0.0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    actual = source.decode(q, s, torch.tensor(1 / 1024))
    torch.testing.assert_close(
        actual.view(rows, cols, 16), scales[..., None] * expected / 1024, rtol=0, atol=0
    )


def test_target():
    # Constant input per sequence gives a check without any BF16 tolerance.
    w = torch.tensor([[2.0, 0.0], [1.0, 1.0]]).bfloat16()
    dy = torch.tensor([[1.0, 2.0], [-3.0, 1.0]]).bfloat16().repeat_interleave(512, 0)
    dx = torch.tensor([[1.0, 3.0], [-3.0, 1.0]]).bfloat16().repeat(512, 1)
    got = study.correct(dx, dy, w, None, None, None, "target")
    assert torch.equal(
        got.float().view(2, 512, 2).mean(1), dy[::512].float() @ w.float()
    )
    assert torch.equal((got[::2] - got[1::2]), (dx[::2] - dx[1::2]))


def test_archive(tmp_path):
    for ext in ("npz", "json"):
        for f in report.DEFAULT.glob("*." + ext):
            (tmp_path / f.name).symlink_to(f.resolve())
    report.report(tmp_path)
    for name in report.TABLES:
        assert (tmp_path / name).read_bytes() == (report.DEFAULT / name).read_bytes()
    for name in ("spikes.csv", "mean_spikes.csv"):
        with (tmp_path / name).open() as f:
            data = list(csv.DictReader(f))
        for opt in report.OPTS:
            rows = [r for r in data if r["opt"] == opt and r["mode"] == "nn"]
            assert [int(r["count"]) for r in rows] == [480, 480, 480, 1440]
            assert sum(int(r["flagged"]) for r in rows[:3]) == int(rows[-1]["flagged"])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM12x",
)
def test_products():
    direct = source.direct
    g = torch.Generator(device="cuda").manual_seed(45)
    x, dy = torch.randn(
        (2, 1024, 512), device="cuda", dtype=torch.bfloat16, generator=g
    )
    w = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    x.requires_grad_()
    w.requires_grad_()
    schedule = {
        "prepack": False,
        "fwd": "projection_wide",
        "dx": "plain",
        "dw": "64x64",
        "parallel": "dw_first",
    }
    state = torch.cuda.get_rng_state()
    y = direct.direct_projection(x, w, **schedule)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    end = torch.cuda.get_rng_state()
    for mode in ("decoded", "both", "target"):
        torch.cuda.set_rng_state(state)
        if mode == "target":
            z = study._Mean.apply(x, w, mode)
        else:
            z = source._Operand.apply(
                x, w, torch.full((2,), mode == "both", device="cuda", dtype=torch.bool)
            )
        a, b = torch.autograd.grad(z, (x, w), dy)
        assert torch.equal(torch.cuda.get_rng_state(), end)
        assert torch.equal(y, z) and torch.equal(dw, b)
        if mode == "decoded":
            assert (a.float() - dx.float()).norm() < 0.001 * dx.float().norm()
        if mode == "both":
            assert torch.equal(a, (dy.float() @ w.float()).bfloat16())
        if mode == "target":

            def pool(t):
                return t.view(2, 512, 512).float().mean(1)

            ref = pool(dy) @ w.float()
            # The per-channel correction can be below one BF16 ULP for
            # many tokens. Check the exact rounded oracle and the residual.
            fp32 = dx.float() + (ref - pool(dx)).repeat_interleave(512, 0)
            torch.testing.assert_close(pool(fp32), ref, atol=1e-7, rtol=1e-6)
            assert torch.equal(a, fp32.bfloat16())
            torch.testing.assert_close(
                pool(a) - ref, pool(a.float() - fp32), atol=1e-7, rtol=1e-6
            )
            assert (pool(a) - ref).norm() < (pool(dx) - ref).norm()
