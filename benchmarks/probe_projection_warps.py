"""Hold pack and K order fixed and vary the number and layout of MMA warps."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
from unittest.mock import patch

import torch
from cutlass import cute
from cutlass.utils import blackwell_helpers

from rtx.configs.pingpong import pingpong_config
from rtx.kernels.eden_projection import HandoffPack
from rtx.kernels.projection_pipeline import Cooperative

from .probe_projection_handoff import P, build
from .probe_projection_transfer import compile_op


def compile_variant(
    wm,
    wn,
    stages,
    store_m,
    store_n,
    slots,
    stripe,
    early,
    *,
    kernel=Cooperative,
    loader_warps=4,
):
    cfg = pingpong_config(fp4=True, tile_k=128, swizzle=stripe)
    op = kernel(P, cfg, outer_factor_mode="pair")
    assert op.blocks == op.count
    op.num_mma_warps = op.tma_load_warp_id = wm * wn
    op.num_threads_per_wg = 32 * wm * wn
    op.threads_per_cta = op.num_threads_per_wg + 32 * loader_warps
    op.mma_warp_shape = (wm, wn, 1)
    op.mma_register_requirement = 104 if wm * wn == 16 else 232
    op.wait_for_pack = True
    op.fixed_projection_scale = True
    op.ab_stage = stages
    op.epi_tile = (store_m, store_n)
    op.epi_stage = slots
    op.prefetch_stage = bool(early)
    op.launch_unroll = 4
    op.math_unroll = 3
    if wn == 4:
        # Pair adjacent N8 fragments of each of the four N warps.
        def permute(*args, **kwargs):
            return 128, cute.make_layout((8, 4, 2), stride=(1, 16, 8)), 64

        with patch.object(blackwell_helpers, "get_permutation_mnk", permute):
            return compile_op(op, cfg)
    return compile_op(op, cfg)


def plans(wm, wn):
    for stages, stripe, early in ((2, 1, 1), (2, 2, 1), (3, 1, 1), (2, 1, 0)):
        for m, n, slots in ((64, 64, 2), (128, 64, 1), (128, 128, 1), (128, 64, 2)):
            if m >= wm * 16:
                yield wm, wn, stages, m, n, slots, stripe, early


def default_build(x, w, spec, copies):
    return build(x, w, HandoffPack(512, True), compile_variant(*spec), copies)


@torch.no_grad()
def screen(schedules, copies, builder=default_build):
    torch.manual_seed(761)
    x = torch.randn(P.m, P.k, device="cuda").bfloat16()
    w = torch.randn(P.n, P.k, device="cuda").mul_(0.02).bfloat16()
    variants = [(4, 2, 2, 64, 64, 2, s, 1) for s in (1, 2)]
    arms = {}
    for spec in dict.fromkeys([*variants, *schedules]):
        key = "_".join(map(str, spec))
        print("building", key, flush=True)
        arms[key] = builder(x, w, spec, copies)
        torch.cuda.synchronize()
    for scale in (0.0, 1e-4, 0.3, 1.0, 4.0, 1.0):
        x.normal_(std=scale)
        w.normal_(std=0.02)
        reference = None
        for key, (graph, out) in arms.items():
            out[-1].view(torch.uint8).fill_(99 if reference is None else 77)
            graph.replay()
            if reference is None:
                reference = out
            else:
                for a, b in zip(out, reference, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                        key,
                        scale,
                    )
    rng = Random(772)
    times = {key: [] for key in arms}
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for j in range(28):
        for key in rng.sample(list(arms), len(arms)):
            g = arms[key][0]
            g.replay()
            a.record()
            for _ in range(128 // copies):
                g.replay()
            b.record()
            b.synchronize()
            if j >= 4:
                times[key].append(a.elapsed_time(b) * 1000 / 128)
    print(sorted((round(median(t), 3), key) for key, t in times.items()), flush=True)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "copies": copies,
        "us": times,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("wm", type=int, choices=(2, 4, 8))
    p.add_argument("wn", type=int, choices=(2, 4))
    p.add_argument("--copies", type=int, choices=(1, 8), default=8)
    a = p.parse_args()
    if a.out.exists() or a.wm * a.wn not in (8, 16):
        raise ValueError("Invalid destination or warp count")
    with torch.cuda.stream(torch.cuda.Stream()):
        a.out.write_text(
            json.dumps(screen(plans(a.wm, a.wn), a.copies), indent=2, allow_nan=False)
        )
