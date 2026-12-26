"""Global clipping across optimizer boundaries for the sparse study."""

import pytest
import torch

from benchmarks.train_dense_situ import _clip_masters


@pytest.mark.parametrize("threshold", [None, 1.0, 4.0])
def test_shared_norm(threshold):
    a, b = torch.zeros(2, 3), torch.zeros(3, 4, 7)
    a.grad = torch.zeros_like(a)
    b.grad = torch.zeros_like(b)
    a.grad[0, 0] = 3
    b.grad[2, 1, 0] = 4
    before = [a.grad.clone(), b.grad.clone()]
    norm = _clip_masters([a, b], threshold)
    assert norm == 5
    for x, original in zip((a, b), before, strict=True):
        if threshold is None:
            assert torch.equal(x.grad, original)
        else:
            torch.testing.assert_close(x.grad, original * (threshold / (5 + 1.0e-6)))
