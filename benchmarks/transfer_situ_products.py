"""Transfer paired SiTU schedules to the E32 H512 shared expert."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_e32_saves as study

DOWN = {"down_parallel": "dw_first"}
BOTH = {**DOWN, "gu_parallel": "dw_first"}
SCHEDULES = {
    "down": DOWN,
    "both": BOTH,
    "half": {**BOTH, "down_dw_tile": "64x128", "gu_dw_tile": "64x128"},
    "wide": {**BOTH, "down_dw_tile": "64x128", "gu_dw_tile": "", "dw_k128": True},
    "full": {**BOTH, "down_dw_tile": "", "gu_dw_tile": "", "dw_k128": True},
}


def run(board, reverse, confirm=False):
    schedules = {"half": SCHEDULES["half"]} if confirm else SCHEDULES
    nv = ("overlap" if board else "joint", 2048, True)
    variants = {"mx": ("mx", 2048, False), "nv": nv, **dict.fromkeys(schedules, nv)}
    data = study.run(
        board, [], bool(board) ^ reverse, variants=variants, shared_products=schedules
    )
    for key, patch in schedules.items():
        assert data["plans"][key]["shared"] == {
            **data["plans"]["nv"]["shared"],
            **patch,
        }
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Expected a new output path")
    study.job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = run(args.board, args.reverse, args.confirm)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
