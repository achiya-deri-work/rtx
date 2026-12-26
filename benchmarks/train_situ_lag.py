"""E128 matched learning reference for a one-update delayed weight outer."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_published_model as job
from . import train_situ_directional as study

control = study.control
ROOT = study.ROOT / "writeback/learning"


class Delayed(job.Update):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.published = []
        assert len(self.banks) == 8
        for index, (p, master, first, second, peak, i) in enumerate(self.banks):
            assert peak.dtype == torch.bfloat16 and peak.numel() == p.numel() // 128
            self.banks[index] = (p, master, first, second, peak.clone(), i)
            self.published.append(peak)
            peak.mul_(2)
        self.growth = self.step.new_zeros(len(self.banks))
        self.pending = [b[4] for b in self.banks]
        self.current = self.peaks()

    def peaks(self):
        return torch.stack([peak.amax() for peak in self.pending]).float()

    @torch.no_grad()
    def __call__(self):
        for src, dst in zip(self.pending, self.published, strict=True):
            torch.mul(src, 2, out=dst)
        norm = super().__call__()
        updated = self.peaks()
        torch.maximum(self.growth, updated / self.current, out=self.growth)
        self.current.copy_(updated)
        return norm


def trial(opt, seed):
    ref_path = study.ROOT / f"{opt}{seed}.json"
    ref = control.study.load(ref_path)
    telemetry = []

    def check(arm, holdout):
        writer = arm.opt
        assert writer.step.item() == arm.cursor == len(arm.history)
        for b in writer.banks:
            assert torch.equal(b[4], job.summaries([b[0]])[0])
        published = torch.stack([peak.amax() for peak in writer.published]).float()
        assert torch.equal(writer.current, writer.peaks())
        ratio = writer.current / (published * 0.5)
        assert torch.all(
            (ratio > 0) & (ratio <= writer.growth) & (writer.growth <= 1792 / 768)
        )
        telemetry.append(
            [
                arm.cursor,
                writer.current.tolist(),
                published.tolist(),
                writer.growth.tolist(),
            ]
        )
        torch.cuda.set_rng_state(arm.rng)
        readings = []
        for t in holdout:
            loss, acc = arm.fn(t)
            readings.append(torch.stack((loss.detach(), acc.detach())))
            del loss, acc
        assert torch.equal(arm.rng, torch.cuda.get_rng_state())
        assert torch.equal(
            published, torch.stack([peak.amax() for peak in writer.published]).float()
        )
        return torch.stack(readings).mean(0).tolist()

    with patch.object(job, "Update", Delayed), patch.object(job.Arm, "check", check):
        result = study.trial(opt, seed)
    for k in (
        "opt",
        "seed",
        "torch",
        "params",
        "tokens",
        "device",
        "zero",
        "init",
        "data",
        "validation",
        "mx",
        "nv",
        "counts",
        "banks",
    ):
        assert result[k] == ref[k], k
    assert result["history"][0] == ref["history"][0]
    assert result["history"][1:100] != ref["history"][1:100]
    result.update(
        lag_control=control.signature(ref_path),
        lag_protocol=control.signature(ROOT / "protocol.md"),
        lag_source=control.signature(Path(__file__)),
        telemetry=telemetry,
        recipe="delayed_directional",
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=control.SEEDS, default=control.SEEDS
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in a.seeds:
            dest = a.out / f"{a.opt}{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            print("start", a.opt, seed, flush=True)
            control.write(dest, trial(a.opt, seed))
            print("saved", dest, flush=True)
