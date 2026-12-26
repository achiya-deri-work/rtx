"""Independent direction, scale and producer checks for dense SiTU experiments."""

import pytest
import torch

from benchmarks.reference_ms_eden import fp4_rne


def score(x, q):
    return (x * q).sum(-1).square() / q.square().sum(-1).clamp_min(1e-25)


def directions(x, grid):
    u = x / x.abs().amax(-1, keepdim=True).clamp_min(2.0**-120)
    return torch.stack([fp4_rne(u * d) for d in grid])


def test_corrected_direction():
    x = torch.randn(
        (512, 16), generator=torch.Generator().manual_seed(461), dtype=torch.float64
    )
    q = directions(x, (6, 4))
    scores = score(x, q)
    e = x.square().sum(-1)
    s = e / (x * q).sum(-1)
    errors = (x - s[..., None] * q).square().sum(-1)
    torch.testing.assert_close(errors, e * (e / scores - 1))
    assert torch.equal(errors.argmin(0), scores.argmax(0))
    assert set(scores.argmax(0).tolist()) == {0, 1}


def test_scope():
    from benchmarks import isolate_situ_angle as study

    a = study.angle
    standard = a.dual.DualGradient
    for k in study.KEYS:
        with study.select(k):
            assert isinstance(a.dual.DualGradient(True, True), a.Dual) == (
                k in ("mlp", "pair_near")
            )
            assert isinstance(a.dual.DualGradient(True, False), a.Dual) == (
                k in ("attention", "pair_near")
            )
        assert a.dual.DualGradient is standard


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM12x",
)
@pytest.mark.parametrize("mode", ["pair", "shift", "three", "four"])
@pytest.mark.parametrize("rotated", [False, True])
def test_pack(mode, rotated):
    from benchmarks import screen_situ_angle as study
    from rtx.kernels.mxfp8_saved import launch

    gen = torch.Generator(device="cuda").manual_seed(819)
    dy = torch.randint(-15, 16, (256, 128), device="cuda", generator=gen).bfloat16()
    dy[:16] = 0
    dy[:, :16] = 0
    sx, sw = torch.rand(2, 128, device="cuda", generator=gen)
    qx, tx, qw, tw, peaks = study.eden._dual_peaks_fake(dy, sx, sw)
    grid = study.angle.GRIDS[mode]
    launch(
        study.angle.Dual(True, rotated, grid=grid),
        *dy.shape,
        dy,
        sx,
        sw,
        qx,
        tx,
        qw,
        tw,
        peaks.new_empty(2 * dy.numel() // 4096),
        peaks,
    )
    torch.testing.assert_close(
        peaks, torch.stack([tx.amax(), tw.amax()]).float(), rtol=0, atol=0
    )
    for raw, sign, packed, tmp in ((dy.T, sx, qx, tx), (dy, sw, qw, tw)):
        x = (study.probe.rotate(raw, sign) if rotated else raw.T.float()).reshape(
            -1, 16
        )
        codes = torch.stack([packed & 15, packed >> 4], dim=-1).view(-1, 16).long()
        table = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        q = table[codes % 8] * torch.where(codes < 8, 1.0, -1.0)
        dots = (x * q).sum(-1)
        s = torch.where(dots > 0, x.square().sum(-1) / dots, 0)
        torch.testing.assert_close(tmp.flatten().float(), s, rtol=0.004, atol=0)
        assert (q[x.abs().amax(-1) == 0] == 0).all()
        # Division can round in either direction at a code boundary. Only
        # compare the ideal best score on unambiguous blocks.
        u = x / x.abs().amax(-1, keepdim=True).clamp_min(1)
        distances = (
            u.abs()[None, :, :, None] * x.new_tensor(grid)[:, None, None, None]
            - x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        ).abs()
        ok = distances.amin((0, 2, 3)) > 1e-5
        assert ok.sum() > 100
        expected = score(x, directions(x, grid)).amax(0)
        torch.testing.assert_close(score(x, q)[ok], expected[ok], rtol=1e-6, atol=0)


def test_report(tmp_path):
    from benchmarks import report_situ_angle as study

    for ext in ("npz", "json"):
        for path in study.DEFAULT.glob("*." + ext):
            (tmp_path / path.name).symlink_to(path.resolve())
    study.report(tmp_path)
    for name in study.TABLES:
        assert (tmp_path / name).read_bytes() == (study.DEFAULT / name).read_bytes()
