"""Logical optimizer weights and exact checkpoint reductions."""

import pytest
import torch

from benchmarks.sparse_muon_study import MUON, logical, summary, virtual_bank


@pytest.mark.parametrize("down", [False, True])
def test_torch_sees_independent_projections(down):
    torch.manual_seed(841)
    shape = (768, 256) if down else (256, 768)
    n = 2 if down else 4
    master = torch.nn.Parameter(torch.randn(n * shape[0], shape[1]))
    reference = [torch.nn.Parameter(t.clone()) for t in master.split(shape[0])]
    bank, grad = virtual_bank(master, down)
    leaves = list(bank.parameters())
    assert len(leaves) == n and all(p.shape == shape for p in leaves)
    assert list(bank.projections)[:2] == (
        ["expert_00_down", "expert_01_down"]
        if down
        else ["expert_00_gate", "expert_00_up"]
    )
    opt = torch.optim.Muon(leaves, lr=0.00035, **MUON)
    ref = torch.optim.Muon(reference, lr=0.00035, **MUON)
    for _ in range(2):
        grad.normal_()
        grad[: shape[0]].zero_()
        for p, g in zip(reference, grad.split(shape[0]), strict=True):
            p.grad = g.clone()
        opt.step()
        ref.step()
        assert torch.equal(master, torch.cat(reference))
        assert all(
            torch.equal(
                opt.state[a]["momentum_buffer"], ref.state[b]["momentum_buffer"]
            )
            for a, b in zip(leaves, reference, strict=True)
        )
    assert len(opt.state) == n
    assert opt.state[leaves[0]]["momentum_buffer"].count_nonzero() == 0


def test_matrix_statistics():
    x = torch.tensor([[[-2, 1], [3, 4]], [[10, 12], [14, 16]]], dtype=torch.bfloat16)
    s = summary(x)
    assert s["median"].tolist() == [2, 13]
    assert s["min"].tolist() == [-2, 10]
    assert s["max"].tolist() == [4, 16]
    torch.testing.assert_close(s["l2"], x.float().flatten(1).norm(dim=1))
    assert summary(logical("scale", torch.tensor(0.5))[1])["median"].item() == 0.5
    n, q = logical("blocks.0.qkv.weight", torch.zeros(2304, 768))
    assert n == [f"blocks.0.{k}.weight" for k in "qkv"]
    assert q.shape == (3, 768, 768)


@pytest.mark.parametrize("mismatch", ["stream", "seed", "train/lr", "train/mask"])
def test_audit_rejects_unmatched_controls(mismatch):
    from copy import deepcopy

    from benchmarks.report_sparse_muon import audit

    a = {"seed": 841, "log_every": 50}
    v = {0: {"stream": "start"}, 500: {"stream": "same"}}
    t = {
        i: {"train/lr": 1e-5, "train/mask": 0.3, "tokens": i * 7680}
        for i in [1, *range(50, 501, 50)]
    }
    b, w, u = deepcopy((a, v, t))
    assert audit(((a, v, t), (b, w, u))) == [0, 500]
    if mismatch == "stream":
        w[500][mismatch] = "changed"
    elif mismatch == "seed":
        b[mismatch] += 1
    else:
        u[50][mismatch] *= 2
    with pytest.raises(ValueError, match="mismatch"):
        audit(((a, v, t), (b, w, u)))


def test_selected_row_multiplier_only():
    from types import SimpleNamespace

    from benchmarks.sparse_muon import MuonPolicy
    from benchmarks.sparse_muon_study import configure

    args = SimpleNamespace(
        arm="swiglu",
        attention="mxfp8",
        qkv="vector",
        warp_norm=True,
        execution="wide",
        outer_scales="hybrid",
        expert_optimizer="dion3x2",
        eval_every=500,
        save_every=500,
        log_every=50,
        keep_eval_checkpoints=True,
        lr=0.00035,
    )
    cfg = {}
    constructor = configure(args, cfg)
    policy = constructor.keywords["policy"]
    assert policy == MuonPolicy(fraction_scale=True)
    assert policy.lr_scale(64) == 2 * MuonPolicy().lr_scale(64)
    assert cfg["muon"] == MUON and args.lr == 0.00035


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_parallel_orthogonalization_matches_serial_step():
    from benchmarks.sparse_muon_streams import StreamSolves

    torch.manual_seed(842)
    with torch.cuda.stream(torch.cuda.Stream()):
        masters = [
            torch.randn(*s, device="cuda") * 0.02 for s in [(1024, 768), (1536, 256)]
        ]
        banks, grads = zip(
            *(virtual_bank(w, bool(i)) for i, w in enumerate(masters)), strict=True
        )
        ps = [p for b in banks for p in b.parameters()]
        refs = [torch.nn.Parameter(p.clone()) for p in ps]
        original = torch.optim.Muon(refs, lr=0.0, **MUON)
        grouped = torch.optim.Muon(ps, lr=0.0, **MUON)
        for p in ps:
            grouped.state[p]["momentum_buffer"] = torch.zeros_like(p)
        fast = StreamSolves(grouped, masters, banks, 3)
        for lr in (0.0, 0.00001, 0.00035, 0.000035):
            for g in grads:
                g.normal_(std=0.0001)
            grads[0][:256].zero_()
            for a, b in zip(refs, ps, strict=True):
                a.grad = b.grad.clone()
            original.param_groups[0]["lr"] = lr
            original.step()
            fast.step(lr)
            for a, b in zip(refs, ps, strict=True):
                assert torch.equal(
                    original.state[a]["momentum_buffer"],
                    grouped.state[b]["momentum_buffer"],
                )
                assert torch.equal(a, b)
