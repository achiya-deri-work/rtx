"""Complete the X/W factorial with a follow-up activation-only intervention."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_muon_forward as job
from .direct_scale_probe import Probe, _gemm, _pack_pair
from .eden_qkv_source import decode

MODES = ("activation",)


class Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        tile = "projection_wide" if w.shape[0] == 1536 else "plain"
        dummy = x.new_empty(0, dtype=torch.float32)
        qx, ax, qw, aw, f = _pack_pair(x, w, dummy, True)
        y = _gemm(qx, qw, ax, aw, f, tile)
        rx = x - decode(qx, ax, f[0])
        dx, sx, _, _, _ = _pack_pair(rx, w, dummy, True)
        return (y.float() + _gemm(dx, qw, sx, aw, f, tile).float()).bfloat16()

    @staticmethod
    def backward(ctx, dy):
        dx, dw, *_ = Probe.backward(ctx, dy)
        return dx, dw


def projection(x, w, mode):
    if (
        mode not in MODES
        or w.shape not in ((512, 512), (1536, 512))
        or x.shape[-1] != 512
    ):
        raise ValueError("Expected D512 QKV or output projection")
    return Activation.apply(x.reshape(-1, 512), w).view(*x.shape[:-1], w.shape[0])


def run(root, seed, report):
    # Bind the correction and its distinct source fingerprint together.
    with patch.object(job, "correction", sys.modules[__name__]):
        return job.train(root, "activation", seed, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, required=True, choices=(0, 1))
    p.add_argument("--root", type=Path, default=job.ROOT)
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with job.saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        for seed in job.study.SEEDS[a.shard :: 2]:
            run(a.root, seed, False)
