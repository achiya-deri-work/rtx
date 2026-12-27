import pytest
import torch
from torch.nn import functional as F

from benchmarks.stable_ce import stable_cross_entropy


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_stable_ce_matches_reference(reduction):
    x = torch.tensor(
        [[5.0, 5.0, -1.0], [2.0, -2000.0, 2.0], [0.0, 1.0, 3.0], [3.0, 1.0, 4.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    y = torch.tensor([0, 1, 2, -100])
    a = stable_cross_entropy(x, y, reduction=reduction)
    b = F.cross_entropy(x, y, reduction=reduction)
    torch.testing.assert_close(a, b)
    dy = torch.randn_like(a)
    torch.testing.assert_close(
        torch.autograd.grad(a, x, dy)[0], torch.autograd.grad(b, x, dy)[0]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_stable_ce_winning_target(dtype):
    x = torch.zeros(3, 257, dtype=dtype)
    x[:, 0] = torch.tensor([16.0, 20.0, 22.0], dtype=dtype)
    x.requires_grad_()
    y = torch.zeros(3, dtype=torch.long)
    a = stable_cross_entropy(x, y, reduction="none")
    tail = 256 * (-x[:, 0].double()).exp()
    torch.testing.assert_close(a.double(), tail.log1p(), atol=0, rtol=2e-6)
    dx = torch.autograd.grad(a.sum(), x)[0]
    expected = (-tail / (1 + tail)).to(dtype)
    torch.testing.assert_close(dx[:, 0], expected, atol=0, rtol=2e-6)
    assert (dx[:, 0] < 0).all()


def test_stable_ce_ignored_rows():
    x = torch.randn(4, 257, requires_grad=True)
    y = torch.full((4,), -100)
    loss = stable_cross_entropy(x, y)
    assert loss.isnan()
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.zeros_like(x))
