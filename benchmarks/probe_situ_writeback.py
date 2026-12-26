"""Check E128 weight ranges for fitting both NVFP4 axes during optimizer writeback."""

import argparse
import json
from pathlib import Path

import torch

from .probe_situ_scale_cycle import PREFILL, base, fit
from .report_nvfp4_tail import write


def limits(peak, outer):
    # Keep BOTH /4 and /6 candidates inside the normal E4M3 range.
    positive = peak[peak > 0]
    return {
        "blocks": peak.numel(),
        "zero": peak.numel() - positive.numel(),
        "min_nonzero": positive.min().item() if positive.numel() else 0.0,
        "max": peak.max().item(),
        "too_small": (positive < 6 * outer / 64).sum().item(),
        "too_large": (positive > 4 * outer * 448).sum().item(),
    }


def probe(root, outer=2**-10):
    for i, opt in enumerate(("adamw", "muon")):
        checkpoint = torch.load(
            root / f"{opt}.pt", map_location="cpu", weights_only=True, mmap=True
        )
        expected = json.loads((PREFILL / f"setup{i}.json").read_text())["meta"]
        assert (
            checkpoint["meta"] == expected
            and base.digest(checkpoint["state"].values()) == expected["weights"]
        )
        for layer in range(4):
            for name in ("gate_up", "down"):
                w = checkpoint["state"][f"layers.{layer}.mlp.{name}"]
                assert w.dtype == torch.bfloat16 and torch.isfinite(w).all()
                live = w.abs().amax().float() * (1 / 1536)
                for axis, weights in (("forward", w), ("dx", w.mT)):
                    blocks = weights.reshape(-1, 16)
                    peak = blocks.abs().amax(-1).float()
                    checks = limits(peak, outer)
                    row = {
                        "opt": opt,
                        "hash": expected["weights"],
                        "layer": layer,
                        "bank": name,
                        "axis": axis,
                        "outer": outer,
                        "dynamic": live.item(),
                        **checks,
                    }
                    if not (checks["too_small"] or checks["too_large"]):
                        # Deterministic systematic sample from all experts, vary the offset by layer.
                        sample = blocks[layer::17].float()
                        norm = sample.square().sum()
                        row.update(
                            sampled=len(sample),
                            relative_dynamic=(fit(sample, live).square().sum() / norm)
                            .sqrt()
                            .item(),
                            relative_fixed=(fit(sample, outer).square().sum() / norm)
                            .sqrt()
                            .item(),
                        )
                    else:
                        row.update(
                            sampled=0, relative_dynamic=None, relative_fixed=None
                        )
                    yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    write(args.out, list(probe(args.checkpoints)))
