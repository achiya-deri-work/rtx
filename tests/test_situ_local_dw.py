"""Precision changes must stay on the selected derivative, stage and block."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks import masked_situ_local_dw as local
from benchmarks import masked_situ_round_axes as axes
from benchmarks import report_situ_local_dw as audit

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Needs SM120",
)


def test_blocks():
    assert tuple(audit.BLOCKS) == local.KEYS and tuple(audit.AXES) == axes.KEYS
    for k in local.KEYS:
        assert list(local.layers(k)) == audit.BLOCKS[k]
    for i in range(6):
        assert axes.masks("first_dw", i) == (False, i < 2)
        assert axes.masks("last_dw", i) == (False, i >= 4)
        assert axes.masks("both", i) == (True, True)
        assert axes.masks("dx", i) == (True, False)
        assert axes.masks("dw", i) == (False, True)
    with pytest.raises(ValueError):
        axes.masks("dw", -1)
    with pytest.raises(ValueError):
        axes.masks("dw", 6)
    with pytest.raises(ValueError):
        axes.masks("invalid", 3)


@gpu
@pytest.mark.parametrize("compiled", [False, True])
def test_local_derivatives(compiled):
    train = local.train
    a = SimpleNamespace(
        seed=741,
        plans=json.loads(
            (local.paths.split.phase.ROOT / "d512/plans.json").read_bytes()
        ),
    )
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    with torch.cuda.stream(torch.cuda.Stream()):
        nv = train.build(a, "publish").layers[0].mlp
        mx = train.Dense(nv, True, a.plans["situ"])
        mixed = local.select(nv, a.plans["situ"])
        params = tuple(nv.parameters())
        x = torch.randn(
            (16, 512, 512), device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        grad = torch.randn_like(x)
        rng = torch.cuda.get_rng_state()

        def run(op):
            if compiled:
                op = torch.compile(
                    op,
                    fullgraph=True,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
            torch.cuda.set_rng_state(rng)
            y = op(x)
            grads = torch.autograd.grad(y, (x, *params), grad)
            return y, *grads, torch.cuda.get_rng_state()

        ref, other, got = map(run, (nv, mx, mixed))
        for i in (0, 1, 4):
            assert torch.equal(got[i], ref[i])
        for i in (2, 3):
            assert not torch.equal(ref[i], other[i])
            assert torch.equal(got[i], other[i])


@gpu
@pytest.mark.parametrize("gate", [False, True])
def test_both_directions(gate):
    torch.manual_seed(105)
    dev = "cuda"

    def packed():
        return [
            torch.randint(256, (256, 128), device=dev, dtype=torch.uint8),
            torch.rand(256, 16, device=dev).to(torch.float8_e4m3fn),
            torch.full((1,), 1 / 32, device=dev),
            torch.rand(128, device=dev),
            torch.rand(256, 16, device=dev, dtype=torch.bfloat16),
            torch.ones(1, device=dev),
        ]

    for i in range(2):
        seeds = torch.randint(2**32, (18,), device=dev, dtype=torch.int64)
        args = packed(), packed(), seeds, 3 * i, 512, 4608, gate, "64x32x128"
        normal = axes.inline._pair(*args)
        nearest = axes.streams.nearest(*args)
        for dw in (False, True):
            result = axes.one_side(*args, dw)
            for j, t in enumerate(result):
                ref = nearest if (j >= 4) == dw else normal
                assert torch.equal(t.view(torch.uint8), ref[j].view(torch.uint8))
            for j in (2, 6):
                assert not torch.equal(
                    normal[j].view(torch.uint8), nearest[j].view(torch.uint8)
                )


def test_magnitude_and_direction():
    # Parallel vectors of lengths 1 and 2, orthogonal unit vectors, identical pair.
    values = np.zeros((1, 2, 3, 2, 6, 1, 6))
    values[:, :, :, 1, :, 0, :3] = np.array([[1, 4, 1], [1, 1, 2], [1, 1, 0]])[
        :, None, :
    ]
    rows = list(
        audit.stage_metrics(
            "muon",
            np.array([1, 1500]),
            ("weight", "update"),
            values,
            ("scaled", "turned", "same"),
            {"all": slice(None)},
        )
    )
    assert len(rows) == 2 * 4 * 3
    for row in rows:
        assert (row["cosine"], row["norm_share"]) == {
            "scaled": (1, pytest.approx(1.0, abs=1e-14)),
            "turned": (0, 0),
            "same": (1, None),
        }[row["mode"]]


def test_rebuild(tmp_path):
    for folder in ("local", "axes"):
        (tmp_path / folder).symlink_to(
            (audit.ROOT / folder).resolve(), target_is_directory=True
        )
    for f in audit.ROOT.glob("*.npz"):
        (tmp_path / f.name).symlink_to(f.resolve())
    audit.report(tmp_path)
    assert (tmp_path / "index.html").read_bytes() == (
        audit.ROOT / "index.html"
    ).read_bytes()
    for key in audit.TABLES:
        name = key + ".csv"
        assert (audit.ROOT / name).read_bytes() == (tmp_path / name).read_bytes()
