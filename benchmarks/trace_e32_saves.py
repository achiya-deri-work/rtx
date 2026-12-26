"""Trace the exact E32 graph pair at updates 13 through 24."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_e32_saves as study


def trace(board, left, right):
    def measure(keys, reverse, create, validate):
        arms = {k: create(k) for k in (left, right)}
        assert all(a.cursor == 12 for a in arms.values())
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for key, arm in arms.items():
            with torch.cuda.nvtx.range("expert_" + key):
                arm.advance(12)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert all(a.cursor == 24 for a in arms.values())
        return {
            "scores": validate(arms),
            "history": {k: a.history for k, a in arms.items()},
        }

    with patch.object(study.job.base.timing, "interleave", measure):
        if right == "half":
            from .transfer_situ_products import SCHEDULES

            assert left == "mx"
            mode = "overlap" if board else "joint"
            variants = {"mx": ("mx", 2048, False), right: (mode, 2048, True)}
            return study.run(
                board,
                [],
                bool(board),
                variants=variants,
                shared_products={right: SCHEDULES[right]},
            )
        if right in ("guard", "tile1", "tile2"):
            assert left == "nv"
            mode = "overlap" if board else "joint"
            variants = {"nv": (mode, 0, False), right: (mode, 2048, True)}
            return study.run(board, [], bool(board), variants=variants)
        return study.run(board, [right], bool(board))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("left", choices=("nv", "mx"))
    p.add_argument(
        "right",
        choices=(
            "nv",
            "overlap",
            "joint",
            "both",
            "all",
            "guard",
            "tile1",
            "tile2",
            "half",
        ),
    )
    args = p.parse_args()
    if args.out.exists() or args.left == args.right:
        p.error("Expected distinct arms and a new output path")
    study.job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = trace(args.board, args.left, args.right)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
