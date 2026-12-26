"""Vary projection forward and backward separately with a matched random-stream check."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from rtx.fp8_bwd import mxfp8_linear_backward

from . import profile_tail_precision as bench
from . import tail_margins
from . import tail_precision as study
from . import tail_projection_split as split
from .direct_scale_probe import projection
from .muon_mixed_forward import B, Mixed, mx

# Projection forward, projection backward, reserve the NVFP4 random draws.
NATIVE = {"nv_fwd": ("nv", "mx", False), "nv_bwd": ("mx", "nv", False)}
SYNC = {"sync_mx": ("mx", "mx", True), "sync_fwd": ("nv", "mx", True)}
ARMS = {**NATIVE, **SYNC}
job = study.job


split_source = split.source


def source():
    return sha256(
        Path(__file__).read_bytes()
        + split_source().encode()
        + Path("rtx/fp8_bwd.py").read_bytes()
    ).hexdigest()


class MXBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, nv, reserve):
        ctx.save_for_backward(x, w)
        ctx.reserve = reserve
        return projection(x, w, mode="base", reserve=False) if nv else mx(x, w)

    @staticmethod
    def backward(ctx, dy):
        if ctx.reserve:
            # Match Probe.backward's draw shape and call site. No result is used.
            torch.rand(dy.numel() // 8 + 256, device=dy.device, dtype=torch.float32)
        x, w = ctx.saved_tensors
        dx, dw = mxfp8_linear_backward(dy.contiguous(), x, w, autotune=False, config=B)
        return dx, dw, None, None


class Direction(nn.Module):
    def __init__(self, old, arm):
        super().__init__()
        self.weight = old.weight
        self.fwd, self.bwd, self.reserve = ARMS[arm]
        self.common = False

    def forward(self, x):
        x = x.contiguous()
        if self.common:
            return nn.functional.linear(x, self.weight)
        flat = x.view(-1, 512)
        if self.bwd == "nv":
            y = Mixed.apply(flat, self.weight, False)
        else:
            y = MXBackward.apply(flat, self.weight, self.fwd == "nv", self.reserve)
        return y.view(*x.shape[:-1], self.weight.shape[0])


@contextmanager
def experiment():
    configure = study._configure
    read = study.read

    def build(model, arm):
        if arm not in ARMS:
            return configure(model, arm)
        for block in model.layers:
            att = block.self_attn
            for key in ("qkv_proj", "out_proj"):
                setattr(att, key, Direction(getattr(att, key), arm))
            if type(block.mlp) is not job.tail.MLP or block.mlp.precision != "nv":
                raise ValueError("Expected NVFP4 SiTU")
        return model

    def checked(root, arm, seed):
        r = read(root, arm, seed)
        if arm in ARMS:
            if r["split_source"] != source():
                raise ValueError("Projection direction source changed")
            f, b, reserve = ARMS[arm]
            forward = read(root, "pre" if f == "nv" else "nv_situ", seed)
            random = read(root, "pre" if b == "nv" or reserve else "nv_situ", seed)
            study.match(r, forward)
            if (
                r["rng"] != random["rng"]
                or r["records"][0]["native"] != forward["records"][0]["native"]
            ):
                raise ValueError("Changed random budget or initial precision")
        return r

    # Reuse the exact same training and identity checks as the QKV/O study.
    with (
        patch.dict(study.ARMS, ARMS),
        patch.object(study, "_configure", build),
        patch.object(study, "read", checked),
        patch.object(split, "source", source),
        patch.object(split, "SPLIT", ARMS),
    ):
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--phase", choices=("native", "sync", "timing"), default="native")
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    args = p.parse_args()
    study.tail_grid.setup()
    tail_margins.check(args.root)
    with experiment(), torch.cuda.stream(torch.cuda.Stream()):
        if args.phase == "timing":
            args.seed = study.SEEDS[args.shard]
            for arm in list(NATIVE)[:: 1 - 2 * args.shard]:
                args.arm = arm
                with study.recipe():
                    bench.run(args)
            return
        arms = list(NATIVE if args.phase == "native" else SYNC)
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for i, seed in enumerate(study.SEEDS[args.shard :: 2]):
            for arm in arms[:: 1 - 2 * (i ^ args.shard)]:
                split.train(args.root, arm, seed, ids)
                study.read(args.root, arm, seed)


if __name__ == "__main__":
    main()
