"""Measure decay-adjusted master changes on the two matched E128 trajectories."""

import argparse
import gc
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import train_situ_wide_rms as study

task = study.parent
job = task.job
STEPS = (1, 10, 100, 500, 1000)
SEED = 721


def masters(opt):
    if isinstance(opt, task.packed.grouped.Update):
        return [w.master for _, w in opt.writers]
    return [master for _, master, *_ in opt.banks]


@torch.no_grad()
def measure(before, arm, step):
    rows = []
    for i, (old, new) in enumerate(zip(before, masters(arm.opt), strict=True)):
        assert new.shape == ((128, 768, 128) if i % 2 else (128, 256, 768))
        assert old.dtype == new.dtype == torch.float32

        def split(w, i=i):
            return (w,) if i % 2 else w.chunk(2, dim=1)

        names = ("down",) if i % 2 else ("gate", "up")
        for name, a, b in zip(names, split(old), split(new), strict=True):
            scale = a.square().mean((1, 2)).sqrt()
            diff = (b - a * arm.opt.rates[0]).square().mean((1, 2)).sqrt()
            assert (diff > 0).all() and (scale > 0).all()
            rows.append(
                (step, i // 2, name, torch.stack((scale, diff), dim=1).tolist())
            )
    return rows


def observe(config, ids, nv, rms):
    advance = job.Arm.advance
    probes = []

    def sample(arm, count):
        end = arm.cursor + count
        for step in STEPS:
            if not arm.cursor < step <= end:
                continue
            if step > arm.cursor + 1:
                advance(arm, step - arm.cursor - 1)
            before = [m.detach().clone() for m in masters(arm.opt)]
            advance(arm, 1)
            probes.extend(measure(before, arm, step))
            del before
        if arm.cursor < end:
            advance(arm, end - arm.cursor)

    with ExitStack() as stack:
        stack.enter_context(patch.object(job.Arm, "advance", sample))
        if rms:
            stack.enter_context(
                patch.object(study.situ_h128_muon, "solve", study.situ_wide_rms.solve)
            )
            stack.enter_context(
                patch.object(
                    study.situ_bank_finish, "muon_bank", study.situ_wide_rms.packed
                )
            )
        arm = (
            task.packed.create(config, ids, "grouped")
            if nv
            else job.Arm(config, "mx", ids)
        )
        arm.advance(STEPS[-1] - arm.cursor)
        task.check(arm)
        return {"history": arm.history, "init": arm.init, "probes": probes}


def run(root):
    config = task.control.configuration(
        "muon", task.control.study.load(task.control.REFERENCE)
    )
    config.seed = SEED
    source = task.arrays(SEED)["train"]
    ids = torch.as_tensor(source[: STEPS[-1]].astype(np.int64), device="cuda")
    with task.packed.test.setup("muon"):
        for rule, folder in (("shape", task.ROOT), ("rms", root)):
            ref = task.control.study.load(folder / f"muon{SEED}.json")
            assert task.digest(source) == ref["hashes"]["train"]
            for k in ("packed", "baseline"):
                print("probe", rule, k, flush=True)
                result = observe(config, ids, k == "packed", rule == "rms")
                assert result["init"] == ref["init"]
                assert result["history"] == ref["history"][k][: STEPS[-1]]
                result.update(
                    device=str(torch.cuda.get_device_properties(0).uuid),
                    seed=SEED,
                    rule=rule,
                    arm=k,
                    sources=study.signatures(),
                    script=task.control.signature(Path(__file__)),
                    torch=str(torch.__version__),
                )
                task.control.write(root / f"probe_{rule}_{k}.json", result)
                print("matched", rule, k, flush=True)
                gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    task.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.root)
