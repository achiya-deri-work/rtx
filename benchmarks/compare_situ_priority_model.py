"""Test E128 packed-weight L2 retention after the shared dX fusion."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.kernels import situ_square_weights

from . import compare_situ_live_loop as pair
from .compare_situ_bank_priority import (
    KeepForward,
    KeepTranspose,
    StreamingSquareWeights,
)
from .situ_shared_dx import Fused


def run(opt, path):
    if path.exists():
        raise FileExistsError(path)
    control = pair.control
    ref = control.study.load(control.REFERENCE)
    a = control.configuration(opt, ref)
    a.steps = ref["steps"]
    a.control = "separate"
    a.reverse = opt == "muon"
    a.inline_phases = True
    a.neighbor_scales = False
    ids = pair.job.make_ids(a, control.study.scale.CORPUS, False)
    counts = {}

    def build(args, key, batches):
        torch._dynamo.reset()
        roles = pair.live.study.inline.ROLES
        rewrite = Fused(roles, 4, 32)
        seen = set()

        def weights(*params):
            gate = params[2]
            cls = StreamingSquareWeights
            if key == "publish":
                cls = KeepTranspose if gate else KeepForward
            seen.add(cls.__name__)
            return cls(*params)

        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            patch.object(situ_square_weights, "StreamingSquareWeights", weights),
        ):
            arm = pair.job.Arm(args, "publish", batches)
        assert seen == (
            {"KeepTranspose", "KeepForward"}
            if key == "publish"
            else {"StreamingSquareWeights"}
        ), seen
        counts[key] = dict(rewrite.counts, packed=sorted(seen))
        print(key, counts[key], flush=True)
        assert rewrite.counts["shared_dx"] == a.depth
        assert all(rewrite.counts[k] == a.depth for k in roles)
        return arm

    with control.study.scale.wide_repair_plans():
        record = pair.job.compare(a, ids, arm_factory=build)
    assert all(
        record[k] == ref[k] for k in ("seed", "params", "init", "data", "validation")
    )
    prev = control.study.load(pair.paths(opt)["nv"])
    for history in record["history"].values():
        assert record["device"] == prev["device"] and history == prev["history"][:524]
    record.update(counts=counts, repeats=a.repeats, gap_s=4, candidate="split")
    control.write(path, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a.opt, a.out)
