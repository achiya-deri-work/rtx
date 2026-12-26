"""Paired E128 updates using the existing direct and segmented repair kernels."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import _routing_hard as hard

from . import train_masked_e128 as large
from .compare_masked_updates import interleave
from .report_masked_e128 import ROOT


def run(board, reverse, stride, control):
    opt = large.OPTS[board]
    ref = json.loads((ROOT / f"{opt}741.json").read_bytes())
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a = large.configure(opt, 741, 32)
    ids, _ = large.batches(large.audit.TOKENS, a)
    held = ids[a.steps :]
    assert large.job.digest([held]) == ref["validation"]
    uses = {}

    def create(key):
        nv = key.startswith("nv")
        uses[key] = 0

        def bins(*args):
            assert args == (131072, 128, 4, True, 4, 256, True), args
            uses[key] += 1
            return stride if key.endswith("_bins") else 0

        with patch.object(hard, "_quota_stride", bins):
            arm = (
                large.packed.create(a, ids, "grouped")
                if nv
                else large.job.Arm(a, "mx", ids)
            )
        assert uses[key] >= a.depth
        large.verify_model(arm, nv)
        large.audit.check(arm)
        assert arm.init == ref["init"] and arm.cursor == 12
        return arm

    def check(arms):
        scores = {}
        for key, arm in arms.items():
            assert (
                arm.history
                == ref["history"]["B" if key.startswith("nv") else "A"][: arm.cursor]
            )
            torch.cuda.set_rng_state(arm.rng)
            large.audit.check(arm)
            scores[key] = large.audit.measure(arm.fn, held)
        one, two = arms[control], arms[control + "_bins"]
        assert scores[control] == scores[control + "_bins"]
        assert torch.equal(one.rng, two.rng)
        large.job.equal(one.opt.state(), two.opt.state())
        return scores

    with large.packed.test.setup(opt) as rewrite:
        result = interleave(
            [control, "mx_bins", "nv_bins"], bool(board) ^ reverse, create, check
        )
    return {
        **result,
        "opt": opt,
        "seed": 741,
        "stride": stride,
        "uses": uses,
        "counts": dict(rewrite.counts),
        "device": ref["device"],
        "torch": ref["torch"],
        "init": ref["init"],
        "reverse": bool(board) ^ reverse,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--control", choices=("mx", "nv"), required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--stride", type=int, choices=(2048, 4096), default=2048)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output")
    large.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(args.board, args.reverse, args.stride, args.control)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
