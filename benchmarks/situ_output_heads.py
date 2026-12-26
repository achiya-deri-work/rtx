"""Experimental per-head Muon update for the input columns of attention O."""

from unittest.mock import patch

import torch

from rtx.kernels.expert_muon import FullMomentum, FullPublish
from rtx.kernels.mxfp8_saved import launch

from . import situ_dense_muon as dense

_original = dense.grouped


def columns(t):
    if (
        t.ndim != 2
        or not t.is_contiguous()
        or t.shape[0] not in (768, 1024)
        or t.shape[0] != t.shape[1]
    ):
        raise ValueError("Expected contiguous square attention output weights")
    return t.view(t.shape[0], -1, 64).transpose(0, 1)


def solve(direction):
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction:
        raise ValueError("Use the full-precision BF16 reduction setting")
    # [heads, 64, hidden] transposed view of the wide input axis of O.
    heads = columns(direction).mT
    norms = torch.linalg.vector_norm(heads, dim=(-2, -1), keepdim=True)
    x = heads / norms.clamp_min_(1e-7)
    for i in range(5):
        # Batched Gram accumulation changes BF16 rounding in all five iterations.
        gram = torch.stack([v @ v.mT for v in x.unbind()])
        delta = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        if i == 4:
            # Write the final products back into the input in logical column order.
            torch.baddbmm(x, delta, x, beta=3.4445, out=heads)
        else:
            x = torch.baddbmm(x, delta, x, beta=3.4445)
    return direction


@torch.no_grad()
def grouped(plan, clip, rates):
    count = 0
    for rows, parts in plan:
        base = parts[0][0]
        if base.shape != (rows, rows):
            _original(((rows, parts),), clip, rates)
            continue
        for p, master, buf in parts:
            if not p.grad.is_contiguous() or p.grad.data_ptr() % 8:
                raise ValueError("Expected aligned O projection gradient")
            direction = torch.empty_like(p)
            launch(FullMomentum(), p.numel(), 1, buf, p.grad, clip, direction)
            solve(direction)
            launch(
                FullPublish(False),
                p.numel(),
                1,
                master,
                direction,
                p,
                p.new_empty(0),
                rates,
            )
            count += 1
    if not count:
        raise ValueError("Missing O weights")


def split():
    return patch.object(dense, "grouped", grouped)
