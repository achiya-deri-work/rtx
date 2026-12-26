"""Verify actual retained storages and both HOME column-pack comparisons."""

import json
from pathlib import Path
from statistics import median

import pytest
import torch

from rtx.experimental_direct_projection import direct_projection

ROOT = (
    Path(__file__).resolve().parents[1]
    / "docs/nvfp4_goal/projection_direct/transfer/retention/partial"
)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0)
    or torch.cuda.get_device_properties(0).multi_processor_count < 128,
    reason="requires one SM120 wave",
)
@pytest.mark.parametrize("bank", ["none", "both", "x", "w"])
def test_column_storage(bank):
    from benchmarks.probe_projection_partial import PartialProjection

    x = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.nn.Parameter(torch.randn_like(x[:512]) * 0.02)
    saved = []

    def observe(t):
        saved.append((t.data_ptr(), t.dtype, t.nbytes))
        return t

    with torch.autograd.graph.saved_tensors_hooks(observe, lambda t: t):
        if bank in ("x", "w"):
            y = PartialProjection.apply(x, w, bank == "x", 4, True)
        else:
            y = direct_projection(x, w, prepack=bank == "both")
    original = [t for t, k in ((x, "x"), (w, "w")) if bank not in ("both", k)]
    assert {ptr for ptr, dt, _ in saved if dt == torch.bfloat16} == {
        t.data_ptr() for t in original
    }
    packed = sum(t.numel() for t, k in ((x, "x"), (w, "w")) if bank in ("both", k))
    assert sum(n for _, dt, n in saved if dt == torch.uint8) == packed // 2
    assert sum(n for _, dt, n in saved if dt == torch.float8_e4m3fn) == packed // 16
    assert (
        sum(n for _, _, n in saved)
        == sum(t.nbytes for t in original) + 9 * packed // 16
    )
    torch.autograd.grad(y, (x, w), torch.randn_like(y))


@pytest.mark.parametrize("gpu", [0, 1])
def test_partial_replay(gpu):
    from benchmarks.compare_situ_backward import ORDERS

    data = json.loads((ROOT / f"gpu{gpu}.json").read_text())
    assert data["shape"] == [4096, 512, 512] and data["reverse"] == bool(gpu)
    assert len(data["plans"]) == 10
    assert set(data["seeds"]) == set(data["plans"]) - {"base4"}
    assert all(seeds == [711, 712, 713] for seeds in data["seeds"].values())
    for bank in ("base", "x", "w"):
        names = [k for k, v in data["plans"].items() if v[0] == bank]
        assert len(names) == (2 if bank == "base" else 4)
        assert data["selected"][bank] == min(
            names, key=lambda name: median(t[0] for t in data["trials"][name])
        )
    assert set(data["pairs"]) == {"x", "w"}
    for row in data["pairs"].values():
        labels = ("candidate", "control") if gpu else ("control", "candidate")
        assert row["replays_per_sample"] == 12
        for order, group, ratios in zip(
            ORDERS, row["groups"], row["ratios"], strict=True
        ):
            assert [v[0] for v in group] == [labels[letter == "B"] for letter in order]
            for j in (1, 2, 3):
                a, b = (
                    median(v[j] for v in group if v[0] == label)
                    for label in ("control", "candidate")
                )
                assert ratios[j - 1] == pytest.approx(a / b)
        r = [1 / median(1 / v for v in c) for c in zip(*row["ratios"], strict=True)]
        assert r == pytest.approx(row["speed"])
