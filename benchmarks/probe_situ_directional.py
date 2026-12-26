"""Compare the two fitted operators on complete sampled H128 matrices."""

import argparse
import json
from pathlib import Path

import torch

from .probe_situ_scale_cycle import PREFILL, base, fit
from .report_nvfp4_tail import write


def decodes(w, outer):
    m, n, k = w.shape
    tiles = w.reshape(m, n // 16, 16, k // 16, 16).transpose(2, 3)
    square = (
        fit(tiles.reshape(-1, 256), outer).view_as(tiles).transpose(2, 3).reshape_as(w)
    )
    row = fit(w.reshape(-1, 16), outer).view_as(w)
    col = fit(w.mT.reshape(-1, 16), outer).reshape_as(w.mT).mT
    return tuple(w + error for error in (square, row, col))


def discrepancy(y, ref):
    return (torch.linalg.vector_norm(y - ref) / torch.linalg.vector_norm(ref)).item()


def probe(w, outer):
    sq, f, b = map(torch.Tensor.double, decodes(w.float(), outer))
    w = w.double()
    gram = w.mT @ w
    err_f, err_b = f - w, b - w
    return {
        "matrices": len(w),
        "square_rel": discrepancy(sq, w),
        "row_rel": discrepancy(f, w),
        "column_rel": discrepancy(b, w),
        "mismatch_over_bf16": (
            torch.linalg.vector_norm(f - b) / torch.linalg.vector_norm(w)
        ).item(),
        "error_cosine": torch.nn.functional.cosine_similarity(
            err_f.flatten(), err_b.flatten(), dim=0
        ).item(),
        "square_gram_rel": discrepancy(sq.mT @ sq, gram),
        "directional_gram_rel": discrepancy(b.mT @ f, gram),
        "forward_only_gram_rel": discrepancy(sq.mT @ f, gram),
        "backward_only_gram_rel": discrepancy(b.mT @ sq, gram),
    }


def run(root):
    for i, opt in enumerate(("adamw", "muon")):
        record = torch.load(
            root / f"{opt}.pt", map_location="cpu", weights_only=True, mmap=True
        )
        expected = json.loads((PREFILL / f"setup{i}.json").read_text())["meta"]
        assert (
            record["meta"] == expected
            and base.digest(record["state"].values()) == expected["weights"]
        )
        for layer in range(4):
            g = torch.Generator().manual_seed(720 + layer)
            idx = torch.randperm(128, generator=g)[:16]
            for name in ("gate_up", "down"):
                bank = record["state"][f"layers.{layer}.mlp.{name}"]
                outer = bank.abs().amax().float() * (1 / 1536)
                for j, w in enumerate(
                    bank[idx].split(128, dim=1) if name == "gate_up" else (bank[idx],)
                ):
                    yield {
                        "optimizer": opt,
                        "layer": layer,
                        "bank": ("gate", "up")[j] if name == "gate_up" else "down",
                        "weights": expected["weights"],
                        **probe(w, outer),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write(a.output, list(run(a.checkpoints)))
