"""Diagnose QKV forward precision at fixed NVFP4 local backward on dense32."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from rtx.experimental_eden_projection import _pack_pair, eden_projection

from . import train_eden_projection as train
from .eden_matrix import SEEDS, make_ids, parameters
from .run_eden_matrix import checked, match

# Labels give the operands or output slices restored to BF16 in forward.
OPERANDS = ("decoded", "x", "w", "xw")
ROLES = ("native", "q", "k", "v", "qk", "qv", "kv", "qkv")


class _Local(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, original):
        return y.view_as(y)

    @staticmethod
    def backward(ctx, dy):
        return None, dy


def decode(q, scales, factor):
    """Decode E2M1 × E4M3 × fixed outer powers of two exactly to BF16."""
    m, b = scales.shape
    s = (
        scales.float()
        .view(m // 128, b // 8, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(m, b, 1)
    )
    nibble = torch.stack((q & 15, q >> 4), -1).view(m, b, 16)
    a = (nibble & 7).float()
    mag = torch.where(a <= 4, a * 0.5, torch.where(a < 7, a - 2, 6.0))
    z = torch.where(nibble < 8, mag, -mag)
    return (z * s * factor).flatten(1).bfloat16()


def replace_forward(arm, x, weight, original):
    if arm in OPERANDS:
        if arm == "xw":
            return linear(x, weight)
        qx, sx, qw, sw, f = _pack_pair(
            x.flatten(0, -2), weight, x.new_empty(0, dtype=torch.float32), True
        )
        a = x if arm == "x" else decode(qx, sx, f[0]).view_as(x)
        b = weight if arm == "w" else decode(qw, sw, f[1])
        return linear(a, b)
    if arm not in ROLES:
        raise ValueError("Unknown intervention")
    if arm == "native":
        return original
    y = linear(x, weight)
    return torch.cat(
        [
            a if name in arm else b
            for name, a, b in zip(
                "qkv", y.chunk(3, -1), original.chunk(3, -1), strict=True
            )
        ],
        -1,
    )


class QKV(train.Projection):
    def __init__(self, layer, mode, stack=False, compact_o=False, tokens=8192, *, arm):
        super().__init__(layer, mode, stack, compact_o, tokens)
        if mode != "fixed" or not stack or compact_o or arm not in OPERANDS + ROLES:
            raise ValueError("Expected fixed NVFP4 stacked projection")
        n, d = self.weight.shape
        if n not in (d, d * 3):
            raise ValueError("Expected MHA")
        self.arm = arm
        self.is_qkv = n == d * 3

    def forward(self, x):
        if not self.is_qkv or self.mode == "bf16" or self.arm == "native":
            return super().forward(x)
        x = x.contiguous()
        native = eden_projection(
            x, self.weight, packing="fixed", joint_dy=True, k128=True
        )
        y = replace_forward(self.arm, x.detach(), self.weight.detach(), native.detach())
        return _Local.apply(y, native)


def source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run(root, arm, tokens):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args = parameters(root / arm, "dense32", "muon", "fixed")
    args.output.mkdir(parents=True, exist_ok=True)
    ids = make_ids(args, tokens, False)
    identity = source_hash()
    control = "decoded" if arm in OPERANDS else "native"
    with patch.object(train, "Projection", lambda *a, **kw: QKV(*a, arm=arm, **kw)):
        for seed in SEEDS:
            dest = args.output / f"fixed-{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            train.run(args, seed, ids)
            r = json.loads(dest.read_text())
            checked(r, "dense32", "muon", "fixed", seed)
            r.update(qkv_forward=arm, qkv_derivative="nvfp4", source_hash=identity)
            if arm != control:
                path = root / control / "dense32" / "muon" / dest.name
                c = json.loads(path.read_text())
                match([c, r])
                if c["qkv_forward"] != control or any(
                    c[k] != r[k]
                    for k in (
                        "source_hash",
                        "recipe_id",
                        "optim_recipe",
                        "qkv_derivative",
                    )
                ):
                    raise ValueError("Changed cohort")
            dest.write_text(json.dumps(r, allow_nan=False, indent=2) + "\n")
            print("DONE", arm, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=OPERANDS + ROLES)
    parser.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    args = parser.parse_args()
    run(args.root, args.arm, args.tokens)
