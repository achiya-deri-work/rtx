"""Wide experts reuse the non-repair sort for up to 32 winners."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("experts", [129, 256, 257, 513, 1024])
def test_short_selection_wide_experts(experts):
    from rtx._routing_topk import _select_row

    gen = torch.Generator(device="cuda").manual_seed(798 + experts)
    scores = torch.randn((37, experts), generator=gen, device="cuda")
    scores[::3].round_()
    scores[1::6].fill_(-torch.inf)
    scores[4::6].zero_()
    for k in (1, 4, 8, 16, 31, 32):
        values, ids = _select_row(scores, k, True)
        ref, order = scores.topk(k, dim=1)
        assert torch.equal(ids, order), (experts, k)
        assert torch.equal(values.view(torch.int32), ref.view(torch.int32))
