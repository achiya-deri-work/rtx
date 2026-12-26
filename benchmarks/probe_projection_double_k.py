"""Feed the D512 warp store in two K256 stages instead of four K128.

Each TMA stage occupies 36 KiB for two payloads and two scale tiles.
The eight warps have two or four private 512-byte exchange slots each.
No scratch overlaps either TMA stage. The panel hook synchronizes each
warp before reading the BF16 exchange and again before reusing a slot.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtx.configs.pingpong import pingpong_config
from rtx.kernels.projection_warp import FrontPack

from . import probe_projection_panels as panels

turns, lane, live = panels.turns, panels.lane, panels.live
BASE = (128, 2, 2, 8, 1)


def plans():
    yield BASE
    for stripe in (1, 2):
        for loaders in (1, 2):
            for slots in (2, 4):
                for early in (0, 1):
                    yield 256, stripe, loaders, slots, early


def build(spec):
    k, stripe, loaders, slots, early = spec
    pack = FrontPack(512, True)
    if tuple(spec) == BASE:
        return pack, lane.gemm(2)
    cfg = pingpong_config(fp4=True, tile_k=k, swizzle=stripe)
    op = panels.Panels(lane.probe.P, cfg, outer_factor_mode="pair")
    op.slots = slots
    op.pair = False
    op.glu_scratch_elems = 8 * slots * 128
    op.threads_per_cta = 256 + 32 * loaders
    op.epi_tile = (64, 64)
    op.epi_stage = 2
    op.wait_for_pack = op.fixed_projection_scale = True
    op.ab_stage = 2
    op.prefetch_stage = bool(early)
    op.launch_unroll = 2
    op.math_unroll = 1
    return pack, lane.probe.compile_op(op, cfg)


def sources():
    p = Path(__file__)
    return {**panels.sources(), p.name: sha256(p.read_bytes()).hexdigest()}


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
