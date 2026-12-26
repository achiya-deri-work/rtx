"""Direct warp-vector stores for the one-wave 4K D512 output projection.

The packer reads W rows in the order that makes each MMA lane own a
contiguous BF16 output vector. The epilogue reverses this transformation in
the store address. No extra weight allocation or matrix transpose is needed.
"""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
from unittest.mock import patch

import torch
from cutlass import BFloat16, Float4E2M1FN, Float32, cute

from rtx.configs.pingpong import pingpong_config
from rtx.kernels.eden_projection import HandoffPack
from rtx.kernels.nvfp4_gemm import _fake_nvfp4_scales
from rtx.kernels.pingpong import HandoffProjectionGemm, PingPongGemm
from rtx.kernels.projection_vector import Packed, VectorStore, set_vector

from . import probe_projection_overlay as sweep
from .probe_projection_handoff import P, build, gemm


class Direct(VectorStore, HandoffProjectionGemm):
    pass


def compile_store(vec, stages):
    if vec not in (2, 4, 8, 16):
        raise ValueError("Expected 2, 4, 8 or 16 BF16 values per vector")
    cfg = pingpong_config(fp4=True, tile_k=128)
    op = Direct(P, cfg, stages)
    set_vector(op, vec)
    return compile_op(op, cfg)


def compile_op(op, cfg):
    def mat(t, m, n):
        return cute.runtime.make_fake_tensor(t, (m, n), stride=(n, 1), assumed_align=16)

    return cute.compile(
        op,
        mat(Float4E2M1FN, P.m, P.k),
        mat(Float4E2M1FN, P.n, P.k),
        _fake_nvfp4_scales(P.m, P.k, cfg),
        _fake_nvfp4_scales(P.n, P.k, cfg),
        mat(BFloat16, P.m, P.n),
        cute.runtime.make_fake_tensor(Float32, (2,), stride=(1,), assumed_align=4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


class Short(PingPongGemm):
    wait_for_pack = True
    num_mma_warps = 4
    num_warp_groups = 1
    tma_load_warp_id = 4
    threads_per_cta = 256
    order_depth = 1
    defer_store_tail = True


def compile_short(name, m, n, stages, epi, slots, wm, grid):
    cfg = pingpong_config(fp4=True, tile_k=128)
    op = Short(P, cfg, outer_factor_mode="pair", dw_tile=(m, n))
    op.ab_stage = stages
    op.blocks = op.count
    op.mma_warp_shape = (wm, 4 // wm, 1)
    op.epi_stage = slots
    op.epi_tile = (64, epi)
    return compile_op(op, cfg)


def short_schedules():
    for n, stages, epi, slots in product((128, 64), (2, 3, 4), (64, 32), (1, 2)):
        smem = stages * (64 * (64 + n) + 2048) + 128 * epi * slots
        if smem <= 49 * 1024:
            yield "short", 64, n, stages, epi, slots, 2, "all"


def short():
    with (
        patch.object(sweep, "schedules", short_schedules),
        patch.object(sweep, "compile_overlay", compile_short),
    ):
        return sweep.screen("short", 8, False)


def run():
    torch.manual_seed(744)
    x = torch.randn(P.m, P.k, device="cuda").bfloat16()
    w = torch.randn(P.n, P.k, device="cuda").mul_(0.02).bfloat16()
    graphs = {"base": build(x, w, HandoffPack(512, True), gemm(4, True), 8)}
    for vec in (2, 4, 8, 16):
        for stages in (4, 3):
            fn = compile_store(vec, stages)
            for warps in (8, 4, 16):
                key = f"{vec}_{stages}_{warps}"
                print(key, flush=True)
                graphs[key] = build(x, w, Packed(512, True, vec, warps), fn, 8)
                torch.testing.assert_close(
                    graphs[key][1][-1], graphs["base"][1][-1], rtol=0, atol=0
                )
    for scale in (0.0, 1e-5, 1.0, 5.0, 1.0):
        x.normal_(std=scale)
        w.normal_(std=0.02)
        for key, (g, out) in graphs.items():
            out[-1].view(torch.uint8).fill_(43 if key == "base" else 125)
            g.replay()
            torch.testing.assert_close(
                graphs[key][1][-1], graphs["base"][1][-1], rtol=0, atol=0
            )
    rng = Random(715)
    times = {k: [] for k in graphs}
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for j in range(24):
        for key in rng.sample(list(graphs), len(graphs)):
            g = graphs[key][0]
            g.replay()
            a.record()
            for _ in range(16):
                g.replay()
            b.record()
            b.synchronize()
            if j >= 4:
                times[key].append(a.elapsed_time(b) * 1000 / 128)
    print(sorted((round(median(v), 3), k) for k, v in times.items()))
    return times


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--short", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(
            json.dumps(short() if a.short else run(), allow_nan=False) + "\n"
        )
