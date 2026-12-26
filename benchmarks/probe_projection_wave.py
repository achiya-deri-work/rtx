"""Single-wave output projection study. Keep the paired kernel for larger grids.

Ownership: block -> 128x128 output -> one 2x2 math warp group -> BF16 TMA.
Warp 4 -> A/B and native scales -> TMA completion -> four MMA warps -> release.
Only WG0 reads the input rings. One pass through K and no next tile or partner.
WG0 -> disjoint C ring -> TMA read completion -> reuse and final tail.
"""

import argparse
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from statistics import median

import torch
from cutlass import BFloat16, Float4E2M1FN, Float32, cute

from rtx.configs.nvfp4 import NVFP4GemmConfig, NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.experimental_eden_projection import _pack_pair
from rtx.fp4 import _packed_fp4_view
from rtx.kernels.nvfp4_gemm import (
    _fake_nvfp4_scales,
    compile_nvfp4_gemm,
    compile_wide_projection,
)
from rtx.kernels.pingpong import PingPongGemm

P = NVFP4Problem(4096, 512, 512)


class OneWave(PingPongGemm):
    num_mma_warps = 4
    num_warp_groups = 1
    tma_load_warp_id = 4
    threads_per_cta = 256
    defer_store_tail = True
    order_depth = 1

    def __init__(self, p, c, ab, epi, stages):
        super().__init__(p, c, outer_factor_mode="pair")
        if self.count != self.blocks or self.k != 512:
            raise ValueError("Only one output tile per CTA and K512")
        size = ab * 144 * c.tile_k + 2 * stages * epi[0] * epi[1]
        if size > 96 * 1024:
            raise ValueError("Stages exceed the shared memory budget")
        self.ab_stage = ab
        self.epi_tile = epi
        self.epi_stage = stages


@lru_cache(maxsize=32)
def compile_wave(p, k, ab, epi, stages):
    c = pingpong_config(fp4=True, tile_k=k)
    kernel = OneWave(p, c, ab, epi, stages)

    def matrix(t, m, n):
        return cute.runtime.make_fake_tensor(t, (m, n), stride=(n, 1), assumed_align=16)

    return cute.compile(
        kernel,
        matrix(Float4E2M1FN, p.m, p.k),
        matrix(Float4E2M1FN, p.n, p.k),
        _fake_nvfp4_scales(p.m, p.k, c),
        _fake_nvfp4_scales(p.n, p.k, c),
        matrix(BFloat16, p.m, p.n),
        cute.runtime.make_fake_tensor(Float32, (2,), stride=(1,), assumed_align=4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3 --ptxas-options '-O3 -v --maxrregcount=255'",
    )


def candidates():
    yield "wide", compile_wide_projection(P, pingpong_config(fp4=True, tile_k=256))
    yield (
        "ping",
        compile_nvfp4_gemm(P, pingpong_config(fp4=True), outer_factor_mode="pair"),
    )
    for k, ab in ((128, 4), (128, 3), (256, 2)):
        for epi, s in (
            ((64, 64), 2),
            ((128, 64), 1),
            ((64, 128), 1),
            ((128, 128), 1),
            ((128, 64), 2),
            ((64, 128), 2),
        ):
            if ab * 144 * k + 2 * s * epi[0] * epi[1] <= 96 * 1024:
                name = f"wave_{k}_{ab}_{epi[0]}_{epi[1]}_{s}"
                print("compile", name, flush=True)
                yield name, compile_wave(P, k, ab, epi, s)
    base = NVFP4GemmConfig(
        atom_layout_m=4,
        epilogue="direct",
        store_vec=1,
        scale_layout="mma128",
        scale_role="tma",
        persistent_waves=1,
    )
    for warps in (2, 4, 8):
        for sched in ("interleaved", "preload"):
            for k, ab in ((128, 4), (256, 2)):
                sw = "64b" if k == 128 else "128b"
                c = replace(
                    base,
                    atom_layout_m=warps,
                    consumer_registers=112 if warps == 8 else 192,
                    tile_k=k,
                    stages=ab,
                    a_swizzle=sw,
                    b_swizzle=sw,
                    mma_schedule=sched,
                )
                if c.rejection(P) is None:
                    yield (
                        f"direct_{warps}_{sched}_{k}",
                        compile_nvfp4_gemm(P, c, outer_factor_mode="pair"),
                    )


def screen():
    torch.manual_seed(732)
    x = torch.randn(P.m, P.k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(P.n, P.k, device="cuda", dtype=torch.bfloat16) * 0.02
    a, sa, b, sb, f = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
    args = (
        _packed_fp4_view(a),
        _packed_fp4_view(b),
        sa.view(P.m // 128, 4, 1024),
        sb.view(P.n // 128, 4, 1024),
    )
    graphs = {}
    for name, fn in candidates():
        y = torch.full_like(x, float("nan"))
        fn(*args, y, f)
        if name == "wide":
            ref = y.clone()
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(64):
                fn(*args, y, f)
        graphs[name] = (g, y)
        print("ok", name, flush=True)
    for i in range(3):
        x.normal_()
        w.normal_(std=0.02)
        x[::7] = 0
        w[::8, 0] = 1.0
        fresh = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        for dst, src in zip((a, sa, b, sb, f), fresh, strict=True):
            dst.copy_(src)
        for g, y in graphs.values():
            y.fill_(float("nan"))
            g.replay()
            torch.testing.assert_close(y, graphs["wide"][1], rtol=0, atol=0)
    us = {name: [] for name in graphs}
    for i in range(12):
        for name in reversed(graphs) if i % 2 else graphs:
            g, _ = graphs[name]
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            g.replay()
            start.record()
            g.replay()
            end.record()
            end.synchronize()
            us[name].append(start.elapsed_time(end) * 1000 / 64)
    for t, name in sorted((median(ts), k) for k, ts in us.items()):
        print(name, round(t, 4), flush=True)
    return us


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(json.dumps(screen(), indent=2) + "\n")
