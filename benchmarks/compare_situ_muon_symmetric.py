"""Pair the symmetric solve with its Torch control and rerun the full loop."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from torch._inductor import config

from . import live_situ_mx_output as live
from .situ_muon_symmetric import install
from .situ_shared_output import SharedOutput

pair = live.pair


def same_precision():
    control = pair.control
    ref = control.study.load(control.REFERENCE)
    a = control.configuration("muon", ref)
    a.steps = ref["steps"]
    a.control = "separate"
    a.reverse = False
    a.inline_phases = True
    ids = pair.job.make_ids(a, control.study.scale.CORPUS, False)
    counts = {}

    def build(args, key, batches):
        torch._dynamo.reset()
        rewrite = SharedOutput(pair.live.study.inline.ROLES, 8, 16)
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            install(True) if key == "publish" else nullcontext(),
        ):
            arm = pair.job.Arm(args, "publish", batches)
        counts[key] = dict(rewrite.counts)
        assert rewrite.counts["shared_dx"] == rewrite.counts["shared_output"] == 4
        return arm

    with control.study.scale.wide_repair_plans():
        doc = pair.job.compare(a, ids, arm_factory=build)
    assert counts["publish"] == counts["separate"]
    assert all(
        doc[k] == ref[k] for k in ("params", "seed", "init", "data", "validation")
    )
    doc.update(counts=counts, repeats=a.repeats, gap_s=4)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("same", "live"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        if args.mode == "same":
            pair.control.write(args.out, same_precision())
        else:
            with install(True):
                live.run("muon", args.out)
