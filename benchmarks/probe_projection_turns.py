"""Test contracting the grid of the D512 4K joint pack before the PDL handoff.

Keep the native 4/6 codec and warp-local consumer. Some pack warps do a
second independent job. The grid can then signal the consumer with fewer
resident CTAs. A signal permits setup only, never early operand reads.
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
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import NativePack

from . import probe_projection_lane16 as lane

study = lane.study
live = study.live
BASE = (12, 9216, 0, 2)


@dataclass(frozen=True)
class TurnPack(NativePack):
    warps: int
    jobs: int
    order: int

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args).launch(
            grid=(self.jobs // self.warps, 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args):
        w, f, qx, sx, qw, sw = args
        nvvm.griddepcontrol("launch_dependents")
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (warp == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        if cutlass.const_expr(self.jobs == 4096):
            self.pack(x, qx, sx, warp, fx)
            self.pack(x, qx, sx, warp + 4096, fx)
            if warp < 1024:
                self.pack(w, qw, sw, warp, fw)
        elif cutlass.const_expr(self.order == 2):
            # Every lane reads both independent rows. No predication.
            if warp < 512:
                self.pack(w, qw, sw, warp, fw)
                self.pack(w, qw, sw, warp + 512, fw)
            else:
                self.pack(x, qx, sx, warp - 512, fx)
                self.pack(x, qx, sx, warp + 3584, fx)
        else:
            # The first 9216 - jobs warps pack two panels each.
            split = 9216 - self.jobs
            if cutlass.const_expr(self.order == 0):
                if warp < 1024:
                    self.pack(w, qw, sw, warp, fw)
                else:
                    self.pack(x, qx, sx, warp - 1024, fx)
                if warp < split:
                    self.pack(x, qx, sx, warp + self.jobs - 1024, fx)
            else:
                if warp < split:
                    self.pack(x, qx, sx, warp + self.jobs - 1024, fx)
                if warp < 1024:
                    self.pack(w, qw, sw, warp, fw)
                else:
                    self.pack(x, qx, sx, warp - 1024, fx)


def plans():
    yield BASE
    for warps in (4, 6, 8, 12, 16):
        for units in (4, 5, 6, 7, 8):
            if units * 1024 % warps:
                continue
            for order in range(1 if units == 4 else 2):
                yield warps, units * 1024, order, 2
        yield warps, 4608, 2, 2


def build(spec):
    warps, jobs, order, stripe = spec
    if spec == BASE:
        return NativePack(512, True), lane.gemm(stripe)
    assert jobs % warps == 0
    return TurnPack(512, True, warps, jobs, order), lane.gemm(stripe)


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
            return study.compare.run(screen, reverse)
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
