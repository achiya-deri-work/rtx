"""D512 mixed projection forward with a single direct NVFP4 backward per weight."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.fp8 import MXFP8Problem, mxfp8_linear

from . import train_muon_forward as job
from .direct_scale_probe import Probe, _gemm, _pack_pair
from .direct_scale_probe import projection as original
from .tune_eden_projection import schedules

ROLES = {"mix_vo": "vo", "mix_all": "qkvo", "mix_o": "o", "mix_v": "v"}
MODES = tuple(ROLES)
F, B = schedules(1, MXFP8Problem(4096, 512, 512))
if schedules(1, MXFP8Problem(4096, 1536, 512)) != (F, B):
    raise ValueError("Expected one common MXFP8 schedule")


def mx(x, w):
    return mxfp8_linear(x, w, autotune=False, dynamic_config=F, backward_config=B)


class Mixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, split):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        if not split:
            return mx(x, w)
        qx, ax, qw, aw, f = _pack_pair(
            x, w[:1024], x.new_empty(0, dtype=torch.float32), True
        )
        qk = _gemm(qx, qw, ax, aw, f, "projection_wide")
        return torch.cat((qk, mx(x, w[1024:])), 1)

    @staticmethod
    def backward(ctx, dy):
        # Keep one dX reduction and the original random stream across the whole QKV.
        dx, dw, *_ = Probe.backward(ctx, dy)
        return dx, dw, None


def projection(x, w, mode):
    if (
        x.shape[-1] != 512
        or w.shape not in ((1536, 512), (512, 512))
        or mode not in ROLES
    ):
        raise ValueError("Expected a mixed D512 projection")
    qkv = w.shape[0] == 1536
    if ("v" if qkv else "o") not in ROLES[mode]:
        return original(x, w, mode="base", reserve=False)
    return Mixed.apply(x.view(-1, 512), w, qkv and "q" not in ROLES[mode]).view(
        *x.shape[:-1], w.shape[0]
    )


def run(root, mode, seed, report=False):
    path = job.study.path(root / mode / "replay", "base", seed)
    fresh = not path.exists()
    with patch.object(job, "correction", sys.modules[__name__]):
        r = job.train(root, mode, seed, report)
    meta = {
        "forward": {k: ("mxfp8" if k in ROLES[mode] else "nvfp4_4of6") for k in "qkvo"},
        "backward": "nvfp4_direct",
        "extra_products": 0,
    }
    if fresh:
        r["mixed_projection"] = meta
        path.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    if r["mixed_projection"] != meta:
        raise ValueError("Incorrect projection metadata")
    if (
        mode == "mix_all"
        and r["records"][0]["native"]
        != job.control(root, "mx", seed)["records"][0]["native"]
    ):
        raise ValueError("MXFP8 initial validation mismatch")
    return r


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
