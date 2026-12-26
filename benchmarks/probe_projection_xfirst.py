"""Give every warp an X tile, with optional W tiles interleaved in the tail."""

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import FrontPack, NativePack

from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (4, 7168, 0)


@dataclass(frozen=True)
class XFirst(NativePack):
    warps: int
    jobs: int
    mode: int

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args).launch(
            grid=(self.jobs // self.warps, 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args):
        w, f, qx, sx, qw, sw = args
        nvvm.griddepcontrol("launch_dependents")
        u = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (u == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        self.pack(x, qx, sx, u, fx)
        if cutlass.const_expr(self.mode == 1):
            # Finish X first. W is in the following 1024 warps.
            if cutlass.const_expr(self.jobs < 8192):  # noqa: SIM102
                if u < 8192 - self.jobs:
                    self.pack(x, qx, sx, u + self.jobs, fx)
            if (u >= 8192 - self.jobs) & (u < 9216 - self.jobs):
                self.pack(w, qw, sw, u + self.jobs - 8192, fw)
        elif cutlass.const_expr(self.mode == 2):
            if u < 1024:
                self.pack(w, qw, sw, u, fw)
            if cutlass.const_expr(self.jobs < 8192):  # noqa: SIM102
                if (u >= 1024) & (u < 9216 - self.jobs):
                    self.pack(x, qx, sx, u + self.jobs - 1024, fx)
        elif cutlass.const_expr(self.mode == 3):
            # Stripe extra W work across the grid, keep each four-warp
            # group uniform. Place the X tail on the remaining warps.
            group = u // 4
            if (group % 4 == 0) & (u < 4096):
                self.pack(w, qw, sw, (group // 4) * 4 + u % 4, fw)
            elif u < 9216 - self.jobs:
                j = u - ((group + 3) // 4) * 4
                if j < 8192 - self.jobs:
                    self.pack(x, qx, sx, j + self.jobs, fx)
            # All W jobs are in [0,4096). The last X tail index can
            # fall beyond the end of that interval only for jobs<5120.
        else:
            # A supplied W is valid only when refreshed for this version.
            if cutlass.const_expr(self.jobs < 8192):  # noqa: SIM102
                if u < 8192 - self.jobs:
                    self.pack(x, qx, sx, u + self.jobs, fx)


def plans():
    yield BASE
    for warps, jobs, mode in product((4, 8), (6144, 6800, 7168, 7680, 8192), (1, 2, 3)):
        if jobs == 8192 and mode == 2:
            continue
        yield warps, jobs, mode


def build(spec):
    pack = FrontPack(512, True) if tuple(spec) == BASE else XFirst(512, True, *spec)
    return pack, lane.gemm(2)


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
