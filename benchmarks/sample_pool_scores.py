"""Collect per-layer post-Sinkhorn scores for paired hard routing replay."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import _routing_hard as hard

from . import e32_route_overlap as ov
from . import train_masked_e128 as large
from .report_masked_e128 import ROOT


def record(e, board, out):
    plans = []
    original = hard.HardRoutingPlan.__init__

    def setup(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self.e == e and self.n == 256 * e:
            plans.append(self)

    def save(arm):
        print("capture", len(plans), arm.cursor, flush=True)
        batches = []
        for step in (44, 268, 524):
            arm.advance(step - arm.cursor)
            torch.cuda.synchronize()
            batch = []
            for plan in plans:
                if (
                    not torch.isfinite(plan.scores).all()
                    or not (plan.loads == 1024).all()
                ):
                    continue
                if batch and any(torch.equal(plan.scores, b["x"]) for b in batch):
                    continue
                batch.append(
                    {
                        "x": plan.scores.clone(),
                        "ids": plan.current.clone(),
                        "rounds": int(plan.phase),
                    }
                )
            print("step", step, [b["rounds"] for b in batch], flush=True)
            batches.append(batch)
        return batches

    with patch.object(hard.HardRoutingPlan, "__init__", setup):
        if e == 128:
            opt = large.OPTS[board]
            ref = json.loads((ROOT / f"{opt}741.json").read_bytes())
            a = large.configure(opt, 741, 32)
            ids, _ = large.batches(large.audit.TOKENS, a)
            with large.packed.test.setup(opt):
                arm = large.packed.create(a, ids, "grouped")
                large.verify_model(arm, True)
                batches = save(arm)
                assert arm.history == ref["history"]["B"][:524]
        else:
            job = ov.study.job

            def once(keys, reverse, create, validate):
                arm = create(keys[0])
                recorded = save(arm)
                validate({keys[0]: arm})
                return {"batches": recorded}

            with patch.object(job.base.timing, "interleave", once):
                batches = ov.run(board, False, ["nv_side_count"], [512, 2])["batches"]
    with out.open("xb") as f:
        torch.save({"e": e, "board": board, "batches": batches}, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("e", type=int, choices=(32, 128))
    p.add_argument("board", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new path")
    if a.e == 32:
        ov.study.job.base.study.setup()
    else:
        large.control.settings()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        record(a.e, a.board, a.out)
