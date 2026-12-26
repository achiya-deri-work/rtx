"""Factorial forward correction on QK, V and O with unchanged direct backward."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_muon_forward as job
from .direct_scale_probe import Probe, _gemm, _pack_pair
from .direct_scale_probe import projection as original
from .eden_qkv_source import decode

MODES = ("v", "vo", "qkv", "o", "qk", "qko")


class Selective(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, start, end):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        dummy = x.new_empty(0, dtype=torch.float32)
        tile = "projection_wide" if w.shape[0] == 1536 else "plain"
        qx, ax, qw, aw, f = _pack_pair(x, w, dummy, True)
        y = _gemm(qx, qw, ax, aw, f, tile)
        # The packed scale layout is local to 128-row tiles. Each logical
        # D512 projection starts on a tile boundary for codes and scales.
        qw, aw = qw[start:end], aw[start:end]
        rx = x - decode(qx, ax, f[0])
        rw = w[start:end] - decode(qw, aw, f[1])
        dx, sx, dw, sw, _ = _pack_pair(rx, rw, dummy, True)
        z = y[:, start:end].float() + _gemm(qx, dw, ax, sw, f, tile).float()
        updated = (z + _gemm(dx, qw, sx, aw, f, tile).float()).bfloat16()
        if start:
            return torch.cat((y[:, :start], updated), 1)
        if end < w.shape[0]:
            return torch.cat((updated, y[:, end:]), 1)
        return updated

    @staticmethod
    def backward(ctx, dy):
        dx, dw, *_ = Probe.backward(ctx, dy)
        return dx, dw, None, None


def span(mode, n):
    if mode not in MODES or n not in (512, 1536):
        raise ValueError("Expected a selective D512 projection")
    if n == 512:
        return (0, 512) if "o" in mode else None
    if "qk" in mode:
        return (0, 1536 if "v" in mode else 1024)
    return (1024, 1536) if "v" in mode else None


def projection(x, w, mode):
    if x.shape[-1] != 512 or w.ndim != 2 or w.shape[1] != 512:
        raise ValueError("Expected D512")
    rows = span(mode, w.shape[0])
    if rows is None:
        return original(x, w, mode="base", reserve=False)
    return Selective.apply(x.reshape(-1, 512), w, *rows).view(*x.shape[:-1], w.shape[0])


def run(root, mode, seed, report=False):
    with patch.object(job, "correction", sys.modules[__name__]):
        return job.train(root, mode, seed, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, required=True, choices=(0, 1))
    p.add_argument("--root", type=Path, default=job.ROOT)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with job.saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(job.study.SEEDS[a.shard :: 2]):
            for mode in a.modes if i == a.shard else reversed(a.modes):
                run(a.root, mode, seed)
