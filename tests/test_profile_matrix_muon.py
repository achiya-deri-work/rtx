"""Exercise logical expert and shared matrices through the paired optimizer adapter."""

import pytest
import torch
from torch import nn

from benchmarks.bounded_matrix_muon import BoundedMuon
from benchmarks.profile_matrix_muon import GroupedMatrixMuon, HiddenMuon, tensors


class Block(nn.Module):
    def __init__(self, width, hidden, experts):
        super().__init__()
        self.qkv_proj = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.mlp = nn.Module()
        self.mlp.router = nn.Linear(width, experts, bias=False)
        self.mlp.shared_gate_up = nn.Parameter(torch.randn(2 * hidden, width))
        self.mlp.shared_down = nn.Parameter(torch.randn(width, hidden))
        self.mlp.gate_up = nn.Parameter(torch.randn(experts, 2 * hidden, width))
        self.mlp.down = nn.Parameter(torch.randn(experts, width, hidden))


@pytest.mark.parametrize("hidden", [8, 16])
@pytest.mark.parametrize("bounded", [False, True])
def test_grouped_sparse_update(hidden, bounded):
    torch.manual_seed(41)
    model = nn.Module()
    model.layers = nn.ModuleList([Block(16, hidden, 4) for _ in range(2)])
    params = list(model.parameters())
    a = [v.detach().clone() for v in params]
    b = [v.detach().clone() for v in params]
    stock, candidate = (
        HiddenMuon(model, a),
        (BoundedMuon(model, b, mib=1) if bounded else GroupedMatrixMuon(model, b)),
    )
    for opt in (stock, candidate):
        assert len(opt.banks) == 4
        assert len(opt.muon.param_groups[0]["params"]) == 14
        assert len(opt.adam.param_groups[0]["params"]) == 2
    for _ in range(4):
        for x, y in zip(a, b, strict=True):
            x.grad = torch.randn_like(x)
            y.grad = x.grad.clone()
        stock.step()
        candidate.step()
        # CPU baddbmm and addmm can differ by BF16 rounding. Scope this
        # routing test to a small master update tolerance only for those
        # 2D matrices. The CUDA study still rejects any state discrepancy.
        logical = {id(v) for v, _ in stock.slices}
        for x, y in zip(
            tensors(model, a, stock), tensors(model, b, candidate), strict=True
        ):
            if id(x) in logical:
                torch.testing.assert_close(x, y, atol=5e-6, rtol=0)
            else:
                assert torch.equal(x, y)
    # Each bank's momentum must be represented in the state comparison.
    for _, buffer, _ in stock.banks:
        assert any(buffer is t for t in tensors(model, a, stock))


def test_balanced_working_set():
    from benchmarks.bounded_matrix_muon import batches

    a = [torch.empty(1024, 1024, device="meta") for _ in range(17)]
    b = [torch.empty(2560, 1024, device="meta") for _ in range(16)]
    groups = list(batches([*a, *b], 64 * 2**20))
    assert [len(g) for g in groups] == [6, 6, 5, 4, 4, 4, 4]
    assert [id(x) for g in groups for x in g] == [id(x) for x in a + b]
    assert len(list(batches(a, 1))) == len(a)
    with pytest.raises(ValueError):
        list(batches(a, 0))
