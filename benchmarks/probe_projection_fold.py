"""D512 4K pack with one shared encoder or a loop over X only.

Job j<1024 owns W[j], the rest own X[j-1024]. Each lane stores the
same four bytes as FrontPack, and lane<16 writes one scale for each
pair of lanes. No shared storage. The consumer waits for every job.
"""

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (4, 7168, 0)


@dataclass(frozen=True)
class Fold(turns.TurnPack):
    @cute.jit
    def unified(self, x, args, job):
        w, _, qx, sx, qw, sw = args
        src, q, s = x.iterator, qx.iterator, sx.iterator
        panel, factor = job - 1024, Float32(1 / 128)
        if job < 1024:
            src, q, s = w.iterator, qw.iterator, sw.iterator
            panel, factor = job, Float32(1 / 1024)
        self.pack(
            cute.make_tensor(src, x.layout),
            cute.make_tensor(q, qx.layout),
            cute.make_tensor(s, sx.layout),
            panel,
            factor,
        )

    @cute.kernel
    def kernel(self, x, args):
        w, f, qx, sx, qw, sw = args
        nvvm.griddepcontrol("launch_dependents")
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (warp == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        if cutlass.const_expr(self.order == 1):
            if cutlass.const_expr(self.jobs == 9216):
                self.unified(x, args, warp)
            else:
                for j in cutlass.range(warp, 9216, self.jobs, unroll=1):
                    self.unified(x, args, j)
        elif cutlass.const_expr(self.order == 2):
            self.unified(x, args, warp)
            if warp < 9216 - self.jobs:
                self.pack(x, qx, sx, warp + self.jobs - 1024, fx)
        else:
            # W and X retain their separate constant scale factors. The
            # first 1024 warps compute W followed by their second job.
            start = warp - 1024
            if warp < 1024:
                self.pack(w, qw, sw, warp, fw)
                start = warp + self.jobs - 1024
            for j in cutlass.range(start, 8192, self.jobs, unroll=1):
                self.pack(x, qx, sx, j, fx)


def plans():
    yield BASE
    for warps in (4, 8, 12):
        for jobs in (7168, 6144, 4608, 9216):
            if jobs % warps:
                continue
            for mode in (1,) if jobs == 9216 else (1, 2, 3):
                yield warps, jobs, mode


def pack(spec):
    return FrontPack(512, True) if tuple(spec) == BASE else Fold(512, True, *spec)


def build(spec):
    return pack(spec), lane.gemm(2)


def sources():
    return {
        **lane.sources(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, turns.__file__))
        },
    }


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
        result = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
