"""Both weight orientations and scatter stay exact under L2 store hints."""

from unittest.mock import patch

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_situ_bank_priority import KeepForward, KeepTranspose
from benchmarks.compare_situ_mx import inputs
from benchmarks.compare_situ_publish import summaries
from rtx.experimental_situ_step import _published_grid, _published_peaks
from rtx.kernels import situ_square_weights


@gpu
@pytest.mark.parametrize("shared", [False, True])
@torch.no_grad()
def test_split_retention_bytes(shared):
    (x, gu, down, _), _, inverse, _ = inputs((8, 128, 4, 768, 128))

    def factory(*args):
        return (KeepTranspose if args[2] else KeepForward)(*args)

    for std in (0.02, 0.0, 1e-23, 0.1):
        gu.normal_(std=std)
        down.normal_(std=std)
        gu[0].fill_(std)
        down[0].zero_()
        x[::9] = 0
        r, f = _published_peaks(x, *summaries((gu, down)), len(gu), False)
        args = x, gu, down, r, f, inverse, 0, 384, True, shared
        ref = _published_grid(*args)
        with patch.object(situ_square_weights, "StreamingSquareWeights", factory):
            out = _published_grid(*args)
        assert len(out) == 12 + 2 * int(shared)
        for a, b in zip(out, ref, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
