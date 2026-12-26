"""Global clipping, logical matrix boundaries and expert writeback."""

from types import SimpleNamespace

import pytest
import torch
from test_situ_eden import gpu
from torch import nn

from benchmarks.compare_situ_published_model import Update, split_rows, summaries
from benchmarks.g2detr_grouped_muon import _batched_zeropower


def test_hidden_splits():
    assert split_rows("layers.0.self_attn.qkv_proj.weight", 2304) == 64
    assert split_rows("layers.1.mlp.shared_gate_up", 1024) == 512
    assert split_rows("layers.2.self_attn.out_proj.weight", 768) == 768


@gpu
@pytest.mark.parametrize("opt", ("adamw", "muon"))
def test_update(opt):
    # Compare the actual CuTe writeback to independent FP32 master updates.
    torch.manual_seed(911)
    model = nn.Module()
    model.config = SimpleNamespace(hidden_size=256)
    model.layers = nn.ModuleList([nn.Module()])
    bank = model.layers[0].mlp = nn.Module()

    def parameter(*shape):
        return nn.Parameter((torch.randn(*shape, device="cuda") * 0.02).bfloat16())

    bank.gate_up = parameter(4, 256, 256)
    bank.down = parameter(4, 256, 128)
    bank.gu_peak, bank.down_peak = summaries((bank.gate_up, bank.down))
    bank.publish = True
    model.other = parameter(64)
    solve = Update(model, opt)
    masters = [p.detach().float() for p in (bank.gate_up, bank.down)]
    if opt == "adamw":
        refs = masters
        ref = torch.optim.AdamW(
            refs, lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95), fused=True
        )
    else:
        refs = [*masters[0].view(-1, 128, 256).unbind(), *masters[1].unbind()]
        ref = torch.optim.Muon(
            refs,
            lr=3e-4,
            weight_decay=0.1,
            adjust_lr_fn="match_rms_adamw",
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
        )
    for std in (0.0001, 1.0, 0.05):
        before = [b[1].clone() for b in solve.banks]
        if opt == "muon":
            for m, src in zip(masters, before, strict=True):
                m.copy_(src)
        for p in model.parameters():
            p.grad = torch.randn_like(p) * std
        norm = solve()
        expected = torch.linalg.vector_norm(
            torch.cat([p.grad.flatten().float() for p in model.parameters()])
        )
        torch.testing.assert_close(norm, expected, rtol=1e-5, atol=0)
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        gu, down = (p.grad.float() * clip for p in (bank.gate_up, bank.down))
        grads = (
            [gu, down]
            if opt == "adamw"
            else [*gu.view(-1, 128, 256).unbind(), *down.unbind()]
        )
        for v, g in zip(refs, grads, strict=True):
            v.grad = g
        ref.step()
        for i, (p, master, momentum, *_) in enumerate(solve.banks):
            assert torch.equal(p, master.bfloat16())
            if opt == "adamw":
                torch.testing.assert_close(master, masters[i], rtol=0, atol=2e-6)
                continue
            # Keep singleton Torch Muon for the momentum and update reference.
            # Separate batched BF16 Newton-Schulz from writeback rounding.
            pieces = refs[8:] if i else refs[:8]
            buf = torch.stack([ref.state[v]["momentum_buffer"] for v in pieces])
            assert torch.equal(momentum, buf.view_as(master))
            look = torch.stack([v.grad for v in pieces]).lerp(buf, 0.95)
            delta = _batched_zeropower(look, (3.4445, -4.775, 2.0315), 5, 1e-7)
            expected = (
                before[i]
                .mul(1 - 3e-5)
                .add_(delta.reshape_as(master), alpha=-3e-4 * 0.2 * 16)
            )
            assert torch.equal(master, expected)
            relative = (master - masters[i]).norm() / (masters[i] - before[i]).norm()
            print("singleton update relative L2", std, i, relative.item())
            assert relative < 0.04
        for live, expected in zip(
            (bank.gu_peak, bank.down_peak),
            summaries((bank.gate_up, bank.down)),
            strict=True,
        ):
            assert torch.equal(live, expected)


def test_published_report():
    from benchmarks.compare_situ_published_model import ROOT
    from benchmarks.report_situ_published_model import rows

    data = list(rows(ROOT / "model"))
    assert len(data) == 24
    assert {(r["experts"], r["optimizer"]) for r in data} == {
        (e, opt) for e in (64, 128) for opt in ("adamw", "muon")
    }
