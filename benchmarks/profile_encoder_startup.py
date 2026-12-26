"""Partition a fresh model startup using the first 12 real updates and CUDA events."""

import argparse
import math
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import torch

from . import deploy_tuned_encoder as deploy

setup = deploy.setup


def profile(board, width, folder, kind):
    out = folder / (kind + ".profile.json")
    if out.exists():
        raise FileExistsError(out)
    log = setup.metadata(board, width, kind)
    opt = log["opt"]
    context = (
        deploy.routed_model(opt, kind, folder)
        if width == 768
        else deploy.dense_model(width, opt, kind, folder)
    )
    replay = deploy.dense.job.Replay
    original = replay.__call__
    steps = []

    def measured(self, tokens, **kw):
        start = setup.stamp()
        result = original(self, tokens, **kw)
        end = setup.stamp()
        arm = self.step.__self__
        events = arm.phase_events
        spans = [x.elapsed_time(y) / 1000 for x, y in pairwise(events)]
        steps.append(
            {
                "step": self.count,
                "seconds": end - start,
                "start": start,
                "end": end,
                "phases": spans,
            }
        )
        return result

    with context as (ref, make, _, rule), patch.object(replay, "__call__", measured):
        log["bindings"] = []
        start = setup.stamp()
        arm = make(log)
        end = setup.stamp()
        assert (
            arm.init == ref["init"]
            and len(steps) == arm.cursor == 12
            and arm.replay.warmup == 8
        )
        assert arm.history == ref["history"]["B" if kind == "nv" else "A"][:12]
        assert arm.replay.graph is not None and torch.equal(
            arm.rng, torch.cuda.get_rng_state()
        )
        live = setup.read(folder / (kind + ".live.json"))
        assert live["counts"] == dict(rule.counts)
        assert torch.isfinite(torch.tensor(arm.history)).all()
        log.update(
            history=arm.history,
            init=arm.init,
            counts=dict(rule.counts),
            startup=end - start,
            steps=steps,
            compiler={
                k: v
                for k, v in torch._dynamo.utils.compilation_time_metrics.items()
                if sum(v) > 0.01 and all(math.isfinite(x) for x in v)
            },
            before_warmup=steps[0]["start"] - start,
            source=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
    setup.save(out, log)
    print(
        "profile",
        opt,
        width,
        kind,
        log["startup"],
        log["before_warmup"],
        steps[0],
        steps[8],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("width", type=int, choices=(512, 768, 1024))
    p.add_argument("folder", type=Path)
    p.add_argument("kind", choices=("mx", "nv"))
    args = p.parse_args()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        profile(args.board, args.width, args.folder, args.kind)
