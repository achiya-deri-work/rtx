"""Independent scale indexing and quality audit checks for routed expert grids."""

import numpy as np
import pytest
import torch

from benchmarks import prefill_e128_row as grids
from benchmarks import report_e128_row as audit


def test_native_byte_permutation():
    m, b = 256, 24
    indices = torch.arange(m * b).reshape(m, b)
    permuted = grids.native(indices).flatten()
    row, block = indices // b, indices % b
    address = (
        ((row // 128) * (b // 8) + block // 8) * 1024
        + block // 4 % 2 * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + block % 4
    )
    assert torch.equal(permuted[address], indices)


def test_grid_pair_selection_and_interleave():
    m, k = 512, 128
    s = torch.ones(m, k // 16).to(torch.float8_e4m3fn)
    square = torch.full((m, k // 2), 0x2A, dtype=torch.uint8), s
    row = torch.full_like(square[0], 0x4C), s.float().mul(2).to(s.dtype)
    factor = torch.tensor(0.25)
    a, b = [grids.decode(*p, factor) for p in (square, row)]
    assert a[0, 0, :2].tolist() == [-0.25, 0.25] and b[0, 0, :2].tolist() == [-1.0, 1.0]
    w = torch.empty(2, 256, k)
    w[:, :128] = torch.tensor([-0.25, 0.25]).repeat(k // 2)
    w[:, 128:] = torch.tensor([-1.0, 1.0]).repeat(k // 2)
    opts, stats = grids.compare(w, True, square, row, factor)
    assert stats["minimum_fraction"] == 0.5 and stats["minimum"] == 0
    chosen = grids.decode(*opts["minimum"], factor)
    assert torch.equal(chosen[::2], a[::2]) and torch.equal(chosen[1::2], b[1::2])
    # Equal errors retain both square operands, even when byte patterns differ.
    zeros = torch.zeros_like(square[0])
    x, _ = grids.compare(w, True, (zeros, s), (zeros | 0x88, row[1]), factor)
    assert torch.equal(x["minimum"][0], zeros)
    assert torch.equal(x["minimum"][1].float(), s.float())


def test_paired_resampling():
    v = np.broadcast_to(np.array([[0.25, -0.5], [0.0, 0.0]]), (64, 2, 2))
    assert np.array_equal(audit.intervals(v), v[:2])


@pytest.mark.parametrize("i", [0, 1])
def test_e128_archive(i):
    raw = audit.load(grids.ROOT, f"scores{i}")
    assert len(audit.check(raw, i)) == 5 and len(audit.weights(raw)) == 8
    raw["scores"]["4096"]["minimum"]["batches"][1][0] += 1
    with pytest.raises(AssertionError):
        audit.check(raw, i)


@pytest.mark.parametrize("gate", [True, False])
def test_routed_weights_with_independent_e2m1_reference(gate):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    from benchmarks.reference_ms_eden import fp4_rne

    rng = torch.Generator(device="cuda").manual_seed(711)

    def sample(*shape):
        return (
            torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)
            * 0.02
        )

    gu = sample(2, 256, 384)
    w = sample(2, 384, 128)
    gu[0, :16, :16] = 0
    w[0, :16, :16] = 0
    for square in (True, False):
        bank = grids.FrozenNV(gu, w, square_weights=square)
        outer = bank.outer[0 if gate else 1]
        src = gu if gate else w
        blocks = src.float().view(2, -1, 16, src.shape[-1] // 16, 16)
        dims = (2, 4) if square else (4,)
        peak = blocks.abs().amax(dims, keepdim=True)

        def candidate(v, peak=peak, outer=outer, blocks=blocks, dims=dims):
            s = (peak / (v * outer)).clamp(2**-6, 448).to(
                torch.float8_e4m3fn
            ).float() * outer
            # Codec._local_candidate rounds the FP32 reciprocal before
            # multiplying. A single divide can move an E2M1 midpoint.
            y = fp4_rne(blocks * s.reciprocal()) * s
            return y, (y - blocks).square().sum(dims, keepdim=True)

        y4, e4 = candidate(4)
        y6, e6 = candidate(6)
        pair = (bank.g, bank.sg) if gate else (bank.b, bank.sb)
        actual = grids.decode(*pair, outer).view_as(src)
        if gate:
            actual = actual.view(2, 128, 2, -1).transpose(1, 2).reshape_as(src)
        err = (actual.reshape_as(blocks) - blocks).square().sum(dims, keepdim=True)
        torch.testing.assert_close(err, torch.minimum(e4, e6), atol=1e-10, rtol=3e-6)
        exact = actual.reshape_as(blocks)
        assert ((exact == y4).all(dims) | (exact == y6).all(dims)).all()


@pytest.mark.parametrize("i", [0, 1])
def test_e32_archive(i):
    from benchmarks import report_e32_row as report

    for name, opt, seed in report.job.saved.cases(i):
        if name != "moe82":
            continue
        raw = audit.load(grids.ROOT, f"row-{opt}-{seed}")
        assert len(report.check(raw, i, opt, seed)) == 6
        raw["scores"]["minimum"]["expert_overlap"][0] = 0.5
        with pytest.raises(AssertionError):
            report.check(raw, i, opt, seed)
