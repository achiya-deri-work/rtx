"""Move the dependency wait and count all four TMA copies at commit on K512.

Apply overrides only during single-threaded compilation of one specialization.
The registered implementation, ABI and backward remain untouched.
"""

import argparse
import json
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import cute
from cutlass._mlir.dialects import lir
from cutlass.cute import experimental as ext
from cutlass.cute.experimental import pipeline
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (0, 0, 2, 2, 2)
STAGE_BYTES = 2 * (128 * 128 // 2 + 128 * 128 // 16)


def plans():
    yield from product((0, 1), (0, 1), (2, 3), (2, 1), (2, 1))


def build(spec):
    late, combined, stages, loaders, stripe = spec
    pack = FrontPack(512, True)
    if spec == BASE:
        return pack, lane.gemm(2)
    assert lane.probe.P.m == 4096 and lane.probe.P.k == lane.probe.P.n == 512
    seen = []
    wait, sync, load = nvvm.griddepcontrol, cute.arch.sync_threads, ext.tma_load

    def defer(kind):
        assert kind == "wait" and not seen
        seen.append("defer")

    def rendezvous():
        assert seen == ["defer"]
        sync()
        wait("wait")
        seen.append("wait")

    def transfer(*args, **kw):
        assert kw["update_expect_tx"] is True
        kw["update_expect_tx"] = False
        seen.append("scale" if "internal_type" in kw else "payload")
        return load(*args, **kw)

    def commit(pipe, state, *, elect_one_sync, elect_leader_cta):
        assert elect_one_sync and elect_leader_cta is None
        assert seen[-4:] == ["payload", "payload", "scale", "scale"]
        seen.append("commit")
        return lir.ProducerCommitOp(
            pipe,
            state,
            tx_count=cutlass.Int32(STAGE_BYTES).ir_value(),
            elect_one_sync=True,
        ).result

    cls = type("Commit_" + "_".join(map(str, spec)), (lane.WarpProjection,), {})
    with ExitStack() as stack:
        if late:
            stack.enter_context(patch.object(nvvm, "griddepcontrol", defer))
            stack.enter_context(patch.object(cute.arch, "sync_threads", rendezvous))
        if combined:
            stack.enter_context(patch.object(ext, "tma_load", transfer))
            stack.enter_context(patch.object(pipeline, "producer_commit", commit))
        op = lane.probe.compile_variant(
            4, 2, stages, 64, 64, 2, stripe, 1, kernel=cls, loader_warps=loaders
        )
    if late:
        assert seen[:2] == ["defer", "wait"]
    if combined:
        assert seen[-1] == "commit"
    return pack, op


def sources():
    p = Path(__file__)
    return {**lane.sources(), p.name: sha256(p.read_bytes()).hexdigest()}


def run(reverse, screen):
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with (
        patch.object(live, "slots", adapter),
        patch.object(live, "capture", lane.capture),
        patch.object(lane, "build", build),
    ):
        if screen:
            return turns.study.compare.run(screen, reverse)
        return live.run(reverse, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--screen", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)
