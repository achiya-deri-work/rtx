"""Half-tile SM120 D512 projection with a warp-private BF16 epilogue.

CTA (r,c) owns [64*r:64*(r+1),128*c:128*(c+1)]. Two M warps
and two N warps map their 32x64 fragments to the same eight panels
as the full tile. Each warp still has 1024 exclusive shared words.
The stages retain the full 128-row scale tile, read with the matching
half offset after TMA completion and before the pipeline release.
"""

import argparse
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from cutlass import cute

from rtx.configs.pingpong import pingpong_config
from rtx.kernels.projection_pipeline import WarpProjection
from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_turns as turns

lane, live = turns.lane, turns.live
BASE = (128, 2, 2, 2)


class Half(WarpProjection):
    # Request the existing 64x128 dense TMA layout. Switch on the
    # register store hook after constructing the ordinary dense tile.
    glu = False
    glu_scratch_elems = 4 * 1024
    num_mma_warps = tma_load_warp_id = 4
    num_threads_per_wg = 128
    mma_warp_shape = (2, 2, 1)
    store_panel = WarpProjection.store_glu

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        # WarpStore uses 128-row tiles. Offset its origin to the upper
        # or lower 64 rows, leaving the N permutation and pitch alone.
        view = cute.make_tensor(out.iterator + tile[0] * 64 * self.n, out.layout)
        self.store_panel(
            acc, coords, view, factors, (0, tile[1], tile[2]), group, partials
        )


@lru_cache(maxsize=20)
def product(stages, stripe, loaders):
    cfg = pingpong_config(fp4=True, tile_k=128, swizzle=1)
    op = Half(lane.probe.P, cfg, outer_factor_mode="pair", dw_tile=(64, 128))
    op.glu = True
    op.swizzle = stripe
    op.threads_per_cta = 128 + 32 * loaders
    op.blocks = op.count
    op.wait_for_pack = op.fixed_projection_scale = op.prefetch_stage = True
    op.ab_stage = stages
    op.epi_tile = (64, 64)
    op.epi_stage = 2
    op.launch_unroll, op.math_unroll = 4, 3
    return lane.probe.compile_op(op, cfg)


def plans():
    yield BASE
    for stages, loaders in ((2, 1), (2, 2), (2, 4), (3, 1)):
        for stripe in (1, 2, 4):
            yield 64, stages, stripe, loaders


def build(spec):
    m, stages, stripe, loaders = spec
    return FrontPack(512, True), lane.gemm(2) if m == 128 else product(
        stages, stripe, loaders
    )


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
        result = run(a.reverse, a.screen)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
