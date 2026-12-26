"""Tune MX dY pack and dX tile with NV dW overlap, keeping the original products."""

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch

from rtx.configs.mxfp8 import MXFP8Problem
from rtx.configs.pingpong import pingpong_config

from . import bench_output_dw_pack as bench

src = bench.source
op = bench.op


def configs():
    plan = json.loads(src.trial.packed.plan_bytes(512, "muon", overlap=True))["out"]
    _, b = src.train.mx_linear(plan["mx"], 8192, 512, 512)
    q = b.dx.quant_a
    g = b.dx.gemm
    quants = [q]
    for vec, load, store in [(4, 64, 32), (8, 128, 32), (4, 64, 8), (2, 32, 16)]:
        for waves in (2, 6):
            quants.append(
                replace(
                    q,
                    quant_vec=vec,
                    load_bits=load,
                    quant_store_bits=store,
                    persistent_waves=waves,
                )
            )
    for math in ("fp32", "bf16x2"):
        quants.append(
            replace(
                q,
                quant_amax="bf16_bits",
                quant_math=math,
                load_bits=64,
                quant_store_bits=32,
            )
        )
    gemms = [
        g,
        replace(g, a_swizzle="128b"),
        replace(g, k_tile_unroll=2),
        replace(g, mma_schedule="preload"),
        replace(g, epilogue="direct", store_vec=1),
        replace(g, raster="m", grid_swizzle=1),
        replace(g, stages=1),
        replace(g, atom_layout_m=2),
        pingpong_config(swizzle=2),
    ]
    for i, quant in enumerate(quants):
        for j, gemm in enumerate(gemms):
            if j and i not in (0, 2, 4):
                continue
            c = replace(b, dx=replace(b.dx, quant_a=quant, gemm=gemm))
            if not c.implementation_rejection(MXFP8Problem(8192, 512, 512)):
                yield f"q{i}g{j}", c


def screen():
    torch.manual_seed(729)
    y, x, w, s = bench.inputs()
    key = bench.config()
    ref = bench.reference(y, x, w, s, key)
    graphs = {}
    keys = {}
    for name, c in configs():
        candidate = src._intern_bwd_config(c)
        for mode in ("dx_first", "dw_first", "paired"):
            graph, out = bench.capture(
                lambda k=candidate, m=mode: op.columns(y, x, w, s, 1, k, m)
            )
            graph.replay()
            assert all(
                torch.equal(u.view(torch.uint8), v.view(torch.uint8))
                for u, v in zip(out, ref, strict=True)
            ), name
            graphs[name + "_" + mode] = graph, out
        keys[name] = candidate
    for dst, new in zip((y, x, w, s), bench.inputs(), strict=True):
        dst.copy_(new)
    ref = bench.reference(y, x, w, s, key)
    for name, (graph, out) in graphs.items():
        graph.replay()
        assert all(
            torch.equal(u.view(torch.uint8), v.view(torch.uint8))
            for u, v in zip(out, ref, strict=True)
        ), name
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def sample(name):
        graph = graphs[name][0]
        events[0].record()
        for _ in range(128):
            graph.replay()
        events[1].record()
        events[1].synchronize()
        return events[0].elapsed_time(events[1]) * 1000 / 128

    order = list(graphs)
    rng = random.Random(435)
    rows = {k: [] for k in graphs}
    for i in range(6):
        rng.shuffle(order)
        for k in order:
            t = sample(k)
            if i:
                rows[k].append(t)
    print(len(rows), sorted([(median(v), k) for k, v in rows.items()])[:8], flush=True)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__,
        "configs": keys,
        "us": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = screen()
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
