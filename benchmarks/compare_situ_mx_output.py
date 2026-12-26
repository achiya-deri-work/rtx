"""Measure MXFP8 shared reductions in the complete compiled E128 loop."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import compare_situ_live_loop as pair
from . import eden_sparse
from .situ_mx_output import Matched, saved
from .situ_shared_dx import TrainingSeeds
from .situ_shared_output import SharedOutput


def run(opt, path, vector=4, lanes=32, mx=False):
    if path.exists():
        raise FileExistsError(path)
    control = pair.control
    ref = control.study.load(control.REFERENCE)
    a = control.configuration(opt, ref)
    a.steps = ref["steps"]
    a.control = "mx" if mx else "separate"
    a.reverse = opt == "muon"
    a.inline_phases = True
    a.neighbor_scales = False
    ids = pair.job.make_ids(a, control.study.scale.CORPUS, False)
    counts = {}

    def build(args, key, batches):
        torch._dynamo.reset()
        roles = pair.live.study.inline.ROLES
        nv = mx and key == "publish"
        fused = key != "separate" and not nv
        rewrite = (
            SharedOutput(roles, vector, lanes)
            if nv
            else Matched(roles, vector, lanes)
            if fused
            else TrainingSeeds(roles)
        )
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            patch.object(eden_sparse, "saved_situ_experts", saved)
            if fused
            else nullcontext(),
        ):
            arm = pair.job.Arm(args, "publish" if nv else "mx", batches)
        counts[key] = dict(rewrite.counts)
        print(key, counts[key], flush=True)
        assert (
            rewrite.counts["mx_output"]
            == rewrite.counts["mx_dx"]
            == (a.depth if fused else 0)
        )
        assert (
            rewrite.counts["shared_output"]
            == rewrite.counts["shared_dx"]
            == (a.depth if nv else 0)
        )
        assert all(rewrite.counts[k] == (a.depth if nv else 0) for k in roles)
        return arm

    with control.study.scale.wide_repair_plans():
        record = pair.job.compare(a, ids, arm_factory=build)
    assert all(
        record[k] == ref[k] for k in ("seed", "params", "init", "data", "validation")
    )
    for k, history in record["history"].items():
        prev = control.study.load(
            pair.paths(opt)["nv" if mx and k == "publish" else "mx"]
        )
        assert record["device"] == prev["device"] and history == prev["history"][:524]
        if opt == "muon":
            orig = "publish" if mx and k == "publish" else "mx"
            for now, old in zip(record["checks"], ref["checks"], strict=True):
                assert now["validation"][k] == old["validation"][orig]
    record.update(counts=counts, vector=vector, lanes=lanes, repeats=a.repeats, gap_s=4)
    control.write(path, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("out", type=Path)
    p.add_argument("--vector", type=int, default=4)
    p.add_argument("--lanes", type=int, default=32)
    p.add_argument("--mx", action="store_true")
    a = p.parse_args()
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a.opt, a.out, a.vector, a.lanes, a.mx)
