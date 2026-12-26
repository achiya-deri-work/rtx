"""Replay the archived bidirectional E128 training pair for phase attribution."""

import argparse
import json
from pathlib import Path

import torch

from . import train_masked_e128 as large
from .report_masked_e128 import ROOT


def run(board):
    opt = large.OPTS[board]
    ref = json.loads((ROOT / f"{opt}741.json").read_bytes())
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a = large.configure(opt, 741, 32)
    ids, _ = large.batches(large.audit.TOKENS, a)
    arms = {}
    with large.packed.test.setup(opt) as rewrite:
        for k in "AB" if board else "BA":
            arm = (
                large.job.Arm(a, "mx", ids)
                if k == "A"
                else large.packed.create(a, ids, "grouped")
            )
            large.verify_model(arm, k == "B")
            large.audit.check(arm)
            assert arm.init == ref["init"] and arm.cursor == 12
            arms[k] = arm
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for k, arm in arms.items():
            with torch.cuda.nvtx.range("expert_mx" if k == "A" else "expert_nv"):
                arm.advance(12)
                torch.cuda.synchronize()
            # Check the process RNG while this arm still owns it.
            large.audit.check(arm)
        torch.cuda.cudart().cudaProfilerStop()
        for k, arm in arms.items():
            assert arm.cursor == 24 and arm.history == ref["history"][k][:24]
        return {
            "opt": opt,
            "seed": 741,
            "init": ref["init"],
            "counts": dict(rewrite.counts),
            "history": {k: arm.history for k, arm in arms.items()},
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output")
    large.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = run(args.board)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
