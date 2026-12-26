"""K512 D512 projection. Vary launch preferences, keep the same pack and math."""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.cutlass_dsl.cutlass import KernelLauncher
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (1, 1, -1, -1)


@dataclass(frozen=True)
class LaunchPack(FrontPack):
    pdl: int
    carveout: int

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args).launch(
            grid=(1792, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            preferred_smem_carveout=self.carveout if self.carveout >= 0 else None,
        )

    @cute.kernel
    def kernel(self, x, args):
        w, f, qx, sx, qw, sw = args
        if cutlass.const_expr(self.pdl == 1):
            nvvm.griddepcontrol("launch_dependents")
        warp = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (warp == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        if warp < 1024:
            self.pack(w, qw, sw, warp, fw)
        else:
            self.pack(x, qx, sx, warp - 1024, fx)
        if cutlass.const_expr(self.pdl == 2):
            nvvm.griddepcontrol("launch_dependents")
        if warp < 2048:
            self.pack(x, qx, sx, warp + 6144, fx)


def plans():
    yield from product((1, 0), (1, 0, 2), (-1, 0, 100), (-1, 100))


@lru_cache(maxsize=8)
def gemm(cluster, pdl, carveout):
    if (cluster, pdl, carveout) == (1, True, -1):
        return lane.gemm(2)
    # Keep the full registered kernel body. Change only this launch at
    # compile time and verify we reached the intended, single-CTA grid.
    launch = KernelLauncher.launch
    seen = []

    def configure(obj, *args, **kwargs):
        assert kwargs["cluster"] == [1, 1, 1] and kwargs["grid"] == [128, 1, 1]
        assert kwargs["block"] == [320, 1, 1] and kwargs["use_pdl"] == pdl
        if not cluster:
            del kwargs["cluster"]
        if carveout >= 0:
            kwargs["preferred_smem_carveout"] = carveout
        seen.append(1)
        return launch(obj, *args, **kwargs)

    def compile_op(op, cfg):
        op.wait_for_pack = pdl
        with patch.object(KernelLauncher, "launch", configure):
            result = original(op, cfg)
        assert seen == [1]
        return result

    original = lane.probe.compile_op
    variant = type(
        f"Launch{cluster}_{int(pdl)}_{carveout + 1}", (lane.WarpProjection,), {}
    )
    with patch.object(lane.probe, "compile_op", compile_op):
        return lane.probe.compile_variant(
            4, 2, 2, 64, 64, 2, 2, 1, kernel=variant, loader_warps=2
        )


def build(spec):
    cluster, signal, producer, consumer = spec
    op = (
        FrontPack(512, True)
        if (signal, producer) == (1, -1)
        else LaunchPack(512, True, signal, producer)
    )
    return op, gemm(cluster, bool(signal), consumer)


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
