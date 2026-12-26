"""The saved square codes must reconstruct every transpose and scale byte."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_situ_mx import inputs
from benchmarks.compare_situ_publish import summaries
from benchmarks.situ_delay_bank import partial, vector
from rtx.experimental_situ_step import _published_grid, _published_peaks


@gpu
@torch.no_grad()
@pytest.mark.parametrize("late", [1, 2, 3])
def test_late_bytes(late):
    (x, gu, down, _), _, inverse, dy = inputs((128, 256, 4, 768, 128))
    for std in (0.018, 0.0, 1e-12, 2.0):
        gu.normal_(std=std)
        down.normal_(std=std)
        gu[0].fill_(std)
        down[3].zero_()
        x.normal_()
        x[::11] = 0
        inverse.copy_(inverse.roll(3, 0))
        r, f = _published_peaks(x, *summaries((gu, down)), 128, True)
        args = x, gu, down, r, f, inverse, 0, 384
        ref = _published_grid(*args, True)
        got = list(partial(*args, late))
        for bit, at, gate, panel in ((1, 0, True, 0), (2, 4, False, 384)):
            if late & bit:
                assert got[at + 2].numel() == got[at + 3].numel() == 0
                got[at + 2], got[at + 3] = vector(
                    got[at], got[at + 1], 128, gate, panel, dy
                )
        for a, b in zip(got, ref, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
