"""Change only QB layout in two replays of the E128 NVFP4 decoder."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from .live_situ_qb_columns import install, live, pair, qb


def compare(opt, warps):
    c = pair.control
    ref = c.study.load(c.REFERENCE)
    a = c.configuration(opt, ref)
    a.steps = ref["steps"]
    a.control = "separate"
    a.reverse = opt == "muon"
    a.inline_phases = True
    ids = pair.job.make_ids(a, c.study.scale.CORPUS, False)
    counts = {}
    original = qb.hard._initialize_native

    def build(args, key, batches):
        torch._dynamo.reset()
        rewrite = live.Matched(
            pair.live.study.inline.ROLES,
            vector=8 if a.reverse else 4,
            lanes=16 if a.reverse else 32,
        )
        fn = partial(qb.initialize, warps=warps) if key == "publish" else original
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            patch.object(qb.hard, "_initialize_native", side_effect=fn) as init,
        ):
            arm = pair.job.Arm(args, "publish", batches)
            counts[key] = init.call_count
            assert counts[key] > 0
        assert rewrite.counts["shared_dx"] == rewrite.counts["shared_output"] == a.depth
        return arm

    with c.study.scale.wide_repair_plans(), install(True):
        doc = pair.job.compare(a, ids, arm_factory=build)
    assert all(
        doc[k] == ref[k] for k in ("params", "seed", "init", "data", "validation")
    )
    assert (
        doc["history"]["publish"]
        == c.study.load(pair.paths(opt)["nv"])["history"][: a.steps]
    )
    doc.update(
        gap_s=4,
        repeats=a.repeats,
        warps=warps,
        plans=counts,
        routing=pair.signature(Path(qb.__file__)),
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("--warps", type=int, choices=(4, 8, 16, 32), default=8)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        pair.control.write(args.out, compare(args.opt, args.warps))
