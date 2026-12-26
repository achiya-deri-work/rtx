"""Frozen BF16 expert weights. Estimate quantization error shared across phases."""

import argparse
import json
from pathlib import Path

import torch

from .reference_ms_eden import fp4_rne
from .report_nvfp4_tail import write
from .train_situ_scale_cycle import ROOT, base, table

PREFILL = ROOT.parent / "trained_inference/transfer/prefill/e128"


def fit(w, outer):
    peak = w.abs().amax(-1, keepdim=True)

    def candidate(divisor):
        raw = peak / (divisor * outer)
        assert raw.max() <= 448
        scale = raw.clamp_min(2**-6).to(torch.float8_e4m3fn).float() * outer
        return fp4_rne(w * scale.reciprocal()) * scale - w

    a, b = candidate(6), candidate(4)
    return torch.where(
        b.square().sum(-1, keepdim=True) < a.square().sum(-1, keepdim=True), b, a
    )


def probe(bank, gate, seed):
    # Sample 16 uniformly selected full logical tiles in every expert.
    e, m, n = bank.shape
    g = torch.Generator().manual_seed(seed)
    tiles = bank.view(e, m // 16, 16, n // 16, 16).transpose(2, 3)
    ids = torch.rand(e, m // 16 * n // 16, generator=g).topk(16).indices
    w = (
        tiles[torch.arange(e)[:, None], ids // (n // 16), ids % (n // 16)]
        .reshape(-1, 256)
        .float()
    )
    outer = bank.abs().amax().float() * (1 / 1536)
    vals = table("cpu")[:, 1 if gate else 3]
    errors = torch.stack([fit(w, outer * v) for v in vals]).double().flatten(1)
    ordinary, phases = errors[-1], errors[:-1]
    energy = ordinary.square().sum()
    avg = phases.mean(0)
    norm = w.double().square().sum()
    unit = torch.nn.functional.normalize(phases, dim=1)
    consecutive = (unit * unit.roll(-1, 0)).sum(1)
    return {
        "tiles": len(w),
        "ordinary_rel_l2": (energy / norm).sqrt().item(),
        "mean_phase_energy_ratio": (
            phases.square().sum() / len(phases) / energy
        ).item(),
        "average_error_energy_ratio": (avg.square().sum() / energy).item(),
        "consecutive_cosine": consecutive.mean().item(),
        "ordinary_aligned_error": (ordinary @ w.flatten().double() / norm).item(),
        "mean_aligned_error": (avg @ w.flatten().double() / norm).item(),
    }


def run(root):
    for i, opt in enumerate(("adamw", "muon")):
        d = torch.load(
            root / f"{opt}.pt", map_location="cpu", weights_only=True, mmap=True
        )
        expected = json.loads((PREFILL / f"setup{i}.json").read_text())["meta"]
        assert (
            d["meta"] == expected
            and base.digest(d["state"].values()) == expected["weights"]
        )
        for layer in range(4):
            for name in ("gate_up", "down"):
                bank = d["state"][f"layers.{layer}.mlp.{name}"]
                yield {
                    "optimizer": opt,
                    "layer": layer,
                    "bank": name,
                    "weights": expected["weights"],
                    **probe(bank, name == "gate_up", 720 + layer),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output, list(run(args.checkpoints)))
