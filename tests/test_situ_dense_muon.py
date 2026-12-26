"""Exact dense Muon grouping, head boundaries and shape restrictions."""

import math

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.report_situ_dense_muon import BASE, load, verify_optimizer
from benchmarks.situ_dense_muon import grouped, groups, reference


def params(d, device, depth=4):
    shapes = ((3 * d, d, 64), (d, d, d), (1024, d, 512), (d, 512, d))
    return [
        (m.bfloat16(), m, torch.zeros_like(m), rows)
        for _ in range(depth)
        for n, k, rows in shapes
        for m in (torch.randn(n, k, device=device) * 0.01,)
    ]


@pytest.mark.parametrize("d", (512, 768, 1024))
def test_head_and_glu_splits(d):
    entries = params(d, "meta")
    plan = groups(entries, d)
    # At D512, O and shared down have identical shapes. Gate and up
    # still form two independent square solves per layer.
    sizes = {512: [4, 8, 4], 768: [4, 4, 4, 4], 1024: [4, 4, 4, 1, 1, 1, 1]}
    assert [len(parts) for _, parts in plan] == sizes[d]
    assert [rows for rows, _ in plan][:4] == [64, d, 512, d][: len(plan)]
    assert sum(p.shape[0] // rows for rows, parts in plan for p, _, _ in parts) == 4 * (
        3 * d // 64 + 1 + 2 + 1
    )
    with pytest.raises(ValueError):
        groups(entries, 640)
    p, m, b, _ = entries[0]
    with pytest.raises(ValueError):
        groups([(p, m, b, 128)], d)


@gpu
@pytest.mark.parametrize("d", (512, 768, 1024))
@torch.no_grad()
def test_grouped_state(d):
    torch.manual_seed(802)
    entries = params(d, "cuda")
    refs = [(p.clone(), m.clone(), b.clone(), r) for p, m, b, r in entries]
    plan = groups(entries, d)
    rates = torch.tensor([1 - 3e-5, -3e-4 * 0.2 * math.sqrt(d)], device="cuda")
    for scale in (0.0, 1e-6, 0.01):
        clip = rates.new_tensor(0.172 if scale > 0.001 else 1.0)
        for (p, *_), (other, *_) in zip(entries, refs, strict=True):
            other.grad = p.grad = torch.randn_like(p) * scale
        reference(refs, clip)
        grouped(plan, clip, rates)
        for actual, expected in zip(entries, refs, strict=True):
            for a, b in zip(actual[:3], expected[:3], strict=True):
                assert torch.equal(a, b)


@pytest.mark.parametrize("gpu", (0, 1))
def test_optimizer_only_control(gpu):
    root = BASE / "dense_muon"
    pair = load(root / f"paired{gpu}serial.json")
    precision = load(root / f"update{gpu}.json")
    verify_optimizer(pair, precision)
    with pytest.raises(AssertionError):
        verify_optimizer(dict(pair, share_input=None), precision)
    pair["history"]["serial"][250][0] += 0.1
    with pytest.raises(AssertionError):
        verify_optimizer(pair, precision)


def test_grouped_reduces_norms_with_reference_shapes(monkeypatch):
    """A larger batch can round BF16 norms differently even before the first GEMM."""
    entries = params(768, "meta")
    for p, *_ in entries:
        p.grad = torch.zeros_like(p)
    clip = torch.ones((), device="meta")
    rates = torch.ones(2, device="meta")
    seen = []
    norm = torch.linalg.vector_norm

    def trace(x, *args, **kwargs):
        seen.append((x.shape, x.stride(), x.dtype))
        return norm(x, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "vector_norm", trace)
    reference(entries, clip)
    expected = seen.copy()
    seen.clear()
    grouped(groups(entries, 768), clip, rates, fused=False)
    assert len(seen) == len(expected) == 16
    assert sorted(seen) == sorted(expected)
