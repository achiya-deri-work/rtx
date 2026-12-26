"""Paired E32 training with direct quota bins and optional shared SiTU guards."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_e32_saves as study


def plans(board, stride, other, tiles=()):
    mode = "overlap" if board else "joint"
    result = {
        "mx": ("mx", 0, False),
        "nv": (mode, 0, False),
        "mx_bins": ("mx", stride, False),
        "bins": (mode, stride, False),
        "guard": (mode, stride, True),
    }
    if other:
        result["other"] = (mode, other, False)
    for t in tiles:
        result[f"tile{t}"] = (mode, stride, True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--stride", type=int, default=2048, choices=(1024, 2048, 4096))
    p.add_argument("--other", type=int, choices=(1024, 2048, 4096))
    p.add_argument("--tiles", nargs="+", type=int, choices=(1, 2, 4), default=())
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists() or args.other == args.stride:
        p.error("Use a fresh output path and distinct strides")
    study.job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = study.run(
            args.board,
            [],
            bool(args.board) ^ args.reverse,
            variants=plans(args.board, args.stride, args.other, args.tiles),
        )
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
