"""Check forced recovery and checkpoint restore into grouped expert publication."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_bank_finish as task

control = task.control
test = task.test


def check(opt, scratch):
    seed = 711
    ref = control.study.load(task.packed.paths(opt, seed)["delayed"])
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    ids = control.stream(a, seed)
    meta = {
        "opt": opt,
        "seed": seed,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "data": control.digest([ids[:3000]]),
        "validation": control.digest([ids[control.LIMIT :]]),
    }
    assert all(ref[k] == v for k, v in meta.items())
    with test.setup(opt), patch.object(test.state, "Update", task.grouped.Update):
        arm = test.create(a, ids)
        assert isinstance(arm.opt, task.grouped.Update) and arm.init == ref["init"]
        arm.advance(100 - arm.cursor)
        task.packed.check("delayed", arm, ref, ids[control.LIMIT :])
        assert not arm.opt.repaired and not arm.opt.flags.any()
        arm, result = test.restart(a, arm, meta, scratch)
        assert arm.cursor == 108 and arm.history == ref["history"][:108]
        assert not arm.opt.repaired and not arm.opt.flags.any()
    return {
        **meta,
        **result,
        "sources": task.sources(),
        "driver": control.signature(Path(__file__)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        control.write(args.out, check(args.opt, args.out.parent))
