"""Check tile ownership for a proposed dual-layout expert update."""

from collections import Counter

import pytest
import torch

from benchmarks.probe_situ_writeback import limits


def test_muon_tile_handoff():
    # BF16Apply H128, columns=2 and stages=3. Offsets count BF16 pairs.
    def word(row, col):
        return 64 * row + ((col // 2) ^ ((row % 8) * 4))

    stores = {}
    for warp in range(8):
        for part in range(8):
            for lane in range(32):
                u = 8 * part + warp
                for j in range(2):
                    v = 4 * lane + 2 * j
                    assert word(u, v) not in stores
                    stores[word(u, v)] = (u, v)
    assert len(stores) == 4096
    # After all masters have been updated, rendezvous once before reloading.
    for warp in range(8):
        for tile in range(4):
            for lane in range(32):
                u = tile * 16 + lane % 16
                for j in range(4):
                    v = 16 * warp + 8 * (lane // 16) + 2 * j
                    assert stores.pop(word(u, v)) == (u, v)
    assert not stores
    assert 16384 + 9216 <= 1024 * 3 * 3 * 4


def test_adamw_tile_ownership():
    # One 16x16 tile per warp. Each lane updates two FP32x4 vectors.
    visits = Counter(
        (lane // 4 + 8 * j, 4 * (lane % 4) + i)
        for lane in range(32)
        for j in range(2)
        for i in range(4)
    )
    assert visits == Counter((i, j) for i in range(16) for j in range(16))


@pytest.mark.parametrize("outer", [1 / 1024, 1 / 768, 1 / 1536])
def test_both_divisors_in_range(outer):
    lo = outer * 6 / 64
    hi = outer * 4 * 448
    report = limits(torch.tensor([0.0, lo / 2, lo, hi, hi * 1.01]), outer)
    assert report["too_large"] == report["too_small"] == report["zero"] == 1
