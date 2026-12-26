"""Checks of singular directions, logical axes and solver arithmetic."""

import numpy as np
import pytest
import torch

from benchmarks import report_situ_spectrum as report
from benchmarks import trace_muon_iterations as path
from benchmarks import trace_situ_spectrum as spectrum


def test_short_axis_and_roles():
    gu = torch.tensor([1.0, 2.0, 4.0, 5.0]).view(2, 2, 1, 1).expand(2, 2, 1280, 512)
    down = torch.tensor([3.0, 6.0]).view(2, 1, 1).expand(2, 512, 1280).clone()
    down[0, 16, 1000] = 9
    x = spectrum.matrices((None, None, gu, down))
    assert x.shape == (6, 1280, 512)
    assert x[:, 0, 0].tolist() == [1, 2, 3, 4, 5, 6]
    assert x[2, 1000, 16] == 9


def test_basis_descends_and_conserves_energy():
    x = torch.randn(2, 13, 9, generator=torch.Generator().manual_seed(491))
    v = spectrum.basis(x)
    terms = (x @ v).square().sum(-2)
    assert (terms[:, 1:] <= terms[:, :-1]).all()
    s = spectrum.project(x, v)
    torch.testing.assert_close(s[:, 0], terms[:, 0])
    torch.testing.assert_close(s[:, 1], terms[:, 1:8].sum(-1))
    torch.testing.assert_close(s.sum(-1), x.square().sum((-1, -2)))


def test_counterfactual_complements(monkeypatch):
    monkeypatch.setattr(spectrum, "solve", lambda x: x)
    g = torch.Generator().manual_seed(486)
    a, b = torch.randn(2, 3, 10, 40, generator=g)
    v = spectrum.basis(a)
    edits = spectrum.counterfactual(a, b, v, a)
    torch.testing.assert_close(edits.sum(1), (b - a).square().sum((1, 2)).expand(4, 3))
    assert (edits[-1, 1] < 1e-8).all()


@pytest.mark.parametrize("shape", [(6, 24, 8), (4, 8, 24), (2, 8, 8)])
def test_batched_bf16_path_matches_optimizer(shape):
    t = torch.randn(*shape, generator=torch.Generator().manual_seed(492)).bfloat16()
    for i, x in enumerate(path.iterations(t, 2, torch.bfloat16)):
        y = path.trace.solver._batched_zeropower(
            t, (3.4445, -4.775, 2.0315), i, 1e-7, norm_batch=2
        )
        assert torch.equal(x, y)
    assert i == 5


def test_preserve_three_head_groups_and_each_situ_matrix(monkeypatch):
    monkeypatch.setattr(path, "SHAPES", ((4, 8, 24), (8, 8, 1), (12, 8, 2), (8, 12, 1)))

    def state(seed):
        g = torch.Generator().manual_seed(seed)
        look = []
        solve = []
        for m, k, n in path.SHAPES:
            z = torch.randn(6 * n, m, k, generator=g).bfloat16()
            y = path.trace.solver._batched_zeropower(
                z, (3.4445, -4.775, 2.0315), 5, 1e-7, norm_batch=n
            )
            look.append(z.reshape(6, n, 1, -1))
            solve.append(y.reshape(6, n, 1, -1))
        return {"look": look, "solve": solve}

    a, b = state(15), state(18)
    x = path.analyze(a, b)
    assert x.shape == (6, 4, 6, 28, 3)
    torch.testing.assert_close(
        x[-1, 0], path.trace.stats(a["solve"], b["solve"])[..., :3]
    )


def test_rebuild(tmp_path):
    for f in report.DEFAULT.glob("*.npz"):
        (tmp_path / f.name).symlink_to(f.resolve())
    report.report(tmp_path)
    for name in ("spectrum.csv", "edits.csv", "iterations.csv"):
        assert (tmp_path / name).read_bytes() == (report.DEFAULT / name).read_bytes()
    result = np.genfromtxt(
        tmp_path / "iterations.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    )
    assert len(result) == 2 * 9 * 6
