"""Numerical and replay checks for D512 per-expert Muon normalization."""

from dataclasses import dataclass

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_e32_muon as muon
from benchmarks import situ_muon_rms as opt
from rtx.kernels.expert_muon_rms import MatrixEnergy, RMSPublish
from rtx.kernels.mxfp8_saved import launch


@pytest.mark.parametrize("warps", [0, 3, 16])
def test_illegal_energy_group(warps):
    with pytest.raises(ValueError):
        MatrixEnergy(warps)


@gpu
@pytest.mark.parametrize("warps", [1, 2, 4, 8])
@torch.no_grad()
def test_rms_tree_and_rounding(warps):
    torch.manual_seed(777)
    d = torch.randn(64, 128, 512, device="cuda", dtype=torch.bfloat16)
    d[0].zero_()
    d[1].fill_(2.0**-40)
    d[2].fill_(2.0**20)
    d[3].zero_()
    d[3, 0, 0] = -0.5
    d[4::2] *= 0.001
    partial = torch.empty((64, 16), device="cuda")
    master = torch.randn_like(d, dtype=torch.float32) * 0.01
    out = torch.empty_like(d)
    peaks = master.new_empty(master.numel() // 1024)
    rates = master.new_tensor([1 - 3e-5, -3e-4])
    ref = (master * rates[0]).add_(opt.exact.normalized(d), alpha=-3e-4)
    launch(MatrixEnergy(warps), 64, 1, d, partial)
    launch(RMSPublish(True), 64, 1, master, d, partial, rates, out, peaks)
    assert torch.equal(master, ref)
    assert torch.equal(out, ref.bfloat16())
    assert torch.equal(peaks, out.abs().view(-1, 1024).amax(1).float())


@dataclass
class Arm:
    opt: object
    values: tuple
    graphs: tuple = ()
    norm: object = None


@gpu
@pytest.mark.parametrize("idx", [0, 5])
@torch.no_grad()
def test_pack_vs_split_on_replay(idx):
    with torch.cuda.stream(torch.cuda.Stream()):
        tr = muon.layer.writers.screen.trace.transfer
        plan = tr.plans(idx)["nv"]
        initial = muon.base.pub.inputs(tr.CASES[idx])[0][1:3]
        grads = [torch.zeros_like(w) for w in initial]

        def arm(cls):
            return Arm(cls(initial, plan, "staged"), (None, None, *grads))

        ref, unit = opt.exact.bind(arm(muon.PerBank), True)
        trials = [
            opt.bind(arm(cls), fused=f)
            for cls in (muon.PerBank, muon.Grouped)
            for f in (False, True)
        ]
        for run, _ in [(ref, unit), *trials]:
            run.opt.restore(initial)
        for magnitude in (0.0, 1e-11, 0.01, 0.0, 0.3):
            for g in grads:
                g.normal_(std=magnitude)
                g[0].zero_()
            grads[0][:, 128:].mul_(1e-4)
            ref.graphs[-1].replay()
            for trial, _ in trials:
                trial.graphs[-1].replay()
                assert torch.equal(ref.norm, trial.norm)
                for a, b in zip(ref.opt.state, trial.opt.state, strict=True):
                    assert torch.equal(
                        a.view(-1).view(torch.uint8), b.view(-1).view(torch.uint8)
                    )
                assert all(not w.violation.item() for w in trial.opt.banks)
        for trial, _ in trials:
            trial.opt.banks[0].next.mul_(0.01)
            trial.graphs[-1].replay()
            assert trial.opt.banks[0].violation.item()
            assert not trial.opt.banks[1].violation.item()
            trial.opt.restore(initial)
            assert not trial.opt.banks[0].violation.item()
