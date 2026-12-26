"""The E128 symmetric products must preserve every BF16 solver iterate."""

import math

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_dense_muon as dense
from benchmarks.probe_situ_dense_muon import fixture
from benchmarks.situ_muon_symmetric import grouped, symmetric
from rtx.kernels.expert_gram_sym import SymGram


@pytest.fixture
def strict():
    backend = torch.backends.cuda.matmul
    original = backend.allow_bf16_reduced_precision_reduction
    try:
        backend.allow_bf16_reduced_precision_reduction = False
        yield
    finally:
        backend.allow_bf16_reduced_precision_reduction = original


@pytest.mark.parametrize("rows", [64, 512, 768, 1024])
def test_experimental_geometry(rows):
    SymGram(rows=rows, width=rows, poly=True, bf16=True)
    with pytest.raises(ValueError):
        SymGram(rows=rows)
    with pytest.raises(ValueError):
        SymGram(rows=rows, width=rows, bf16=True, dense=True)


@gpu
@pytest.mark.parametrize(
    "n,r,w,tall",
    [
        (144, 64, 768, False),
        (4, 768, 768, False),
        (4, 512, 768, True),
        (12, 512, 768, False),
        (4, 1024, 1024, False),
    ],
)
def test_direct_products(strict, n, r, w, tall):
    gen = torch.Generator(device="cuda").manual_seed(677)
    x = torch.randn(
        (n, w, r) if tall else (n, r, w),
        device="cuda",
        generator=gen,
        dtype=torch.bfloat16,
    )
    if tall:
        x = x.mT
    x[0].zero_()
    x[1, 2].copy_(x[1, 1])
    x = x / torch.linalg.vector_norm(x, dim=(-1, -2), keepdim=True).clamp_min(1e-7)
    for _ in range(5):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        g = symmetric(x, False, 64, 3, 4)
        assert torch.equal(g, gram)
        assert torch.equal(symmetric(g, True, 64, 3, 4), poly)
        x = torch.baddbmm(x, poly, x, beta=3.4445)


@gpu
@pytest.mark.parametrize("join", [False, True])
@pytest.mark.parametrize("depth", [4, 8])
def test_state(strict, join, depth):
    entries = fixture(
        768,
        depth,
        [(2304, 768, 64), (768, 768, 768), (1024, 768, 512), (768, 512, 768)],
    )
    refs = [(p.clone(), m.clone(), b.clone(), rows) for p, m, b, rows in entries]
    rates = torch.tensor([1 - 3e-5, -3e-4 * 0.2 * math.sqrt(768)], device="cuda")
    plan = dense.groups(entries, 768)
    for scale in (0.0, 1e-8, 0.002, 0.1):
        clip = rates.new_tensor(1.0 if scale < 0.001 else 0.127)
        for (p, *_), (other, *_) in zip(entries, refs, strict=True):
            p.grad = other.grad = torch.randn_like(p) * scale
        dense.grouped(dense.groups(refs, 768), clip, rates)
        grouped(plan, clip, rates, join=join)
        for current, reference in zip(entries, refs, strict=True):
            for a, b in zip(current[:3], reference[:3], strict=True):
                assert torch.equal(a, b)
