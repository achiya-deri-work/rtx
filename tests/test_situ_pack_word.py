"""Packed E2M1 words and optional paired scales must preserve the entire grid."""

from unittest.mock import patch

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import compare_situ_partner_tiles as trial
from benchmarks.compare_situ_mx import inputs
from benchmarks.compare_situ_publish import summaries
from rtx.experimental_situ_step import _published_grid, _published_peaks


@gpu
@pytest.mark.parametrize("policy", ["both", "bothpair"])
@torch.no_grad()
def test_word_grid(policy):
    (x, gu, down, _), _, inverse, _ = inputs((8, 128, 4, 768, 128))
    bank, scatter = trial.WORD[policy]
    for std in (0.02, 0.0, 1e-23, 0.1):
        gu.normal_(std=std)
        down.normal_(std=std)
        gu[0].fill_(std)
        down[0].zero_()
        x[::9] = 0
        r, f = _published_peaks(x, *summaries((gu, down)), len(gu), False)
        args = x, gu, down, r, f, inverse, 0, 384, True, True
        expected = _published_grid(*args)
        with (
            patch.object(trial.policies.square, "StreamingSquareWeights", bank),
            patch.object(trial.situ_grouped_scatter, "WarpScatter", scatter),
        ):
            actual = _published_grid(*args)
        for a, b in zip(expected, actual, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
