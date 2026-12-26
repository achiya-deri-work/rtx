"""Explore overlap and D512 output tiles. Follow up with paired training graphs."""

import argparse
import functools
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.configs.nvfp4 import NVFP4GemmConfig, NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_eden_projection import _pack_pair
from rtx.fp4 import _packed_fp4_view
from rtx.kernels.nvfp4_gemm import compile_nvfp4_gemm, compile_wide_projection

from .compare_eden_forward_save import SHAPES
from .compare_eden_pack import validate
from .compare_situ_mx import capture, screen

PROBLEM = NVFP4Problem(4096, 512, 512)


def candidates():
    yield "ping", pingpong_config(fp4=True)
    yield "wide", pingpong_config(fp4=True, tile_k=256)
    for m, n in [(4, 2), (4, 1), (2, 2), (8, 2)]:
        for sched in ["interleaved", "preload"]:
            for ep in ["tma", "direct"]:
                for k, s in [(128, 3), (128, 2), (256, 1), (128, 4)]:
                    sw = "64b" if k == 128 else "128b"
                    c = NVFP4GemmConfig(
                        tile_k=k,
                        stages=s,
                        atom_layout_m=m,
                        atom_layout_n=n,
                        mma_schedule=sched,
                        epilogue=ep,
                        a_swizzle=sw,
                        b_swizzle=sw,
                        scale_layout="mma128",
                        scale_role="tma",
                        consumer_registers=112 if m * n == 16 else 192,
                        persistent_waves=1,
                    )
                    if c.rejection(PROBLEM) is None:
                        yield f"{m}x{n}_{sched}_{ep}_{k}_{s}", c


def forward(path):
    p = PROBLEM
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(731)
        x, w = [
            torch.randn(*s, device="cuda").mul_(a).bfloat16()
            for s, a in [((p.m, p.k), 1.0), ((p.n, p.k), 0.02)]
        ]
        a, sa, b, sb, f = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        graphs = {}
        results = {}
        for name, c in candidates():
            print(name, flush=True)
            fn = (
                compile_wide_projection(p, c)
                if name == "wide"
                else compile_nvfp4_gemm(p, c, outer_factor_mode="pair")
            )
            y = x.new_empty((p.m, p.n))
            args = (
                _packed_fp4_view(a),
                _packed_fp4_view(b),
                sa.view(p.m // 128, p.k // 128, 1024),
                sb.view(p.n // 128, p.k // 128, 1024),
                y,
                f,
            )
            fn(*args)
            if name == "ping":
                ref = y.clone()
            if not torch.equal(y, ref):
                print("reject", name, flush=True)
                continue
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for j in range(64):
                    fn(*args)
            y.zero_()
            g.replay()
            assert torch.equal(y, ref)
            graphs[name] = (g, args)
            results[name] = {"config": asdict(c), "us": []}
        for i in range(10):
            for name in list(graphs)[:: 1 if i % 2 == 0 else -1]:
                g, args = graphs[name]
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                g.replay()
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                results[name]["us"].append(a.elapsed_time(b) * 1000 / 64)
        print(
            sorted(
                (round(statistics.median(row["us"]), 3), name)
                for name, row in results.items()
            ),
            flush=True,
        )
        path.write_text(json.dumps(results, indent=2))


def overlap(path):
    out = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (4, 0, 1, 3):
            m, d, n = SHAPES[i]
            torch.manual_seed(731)
            x, w, y = [
                torch.randn(*s, device="cuda").mul_(a).bfloat16()
                for s, a in [((m, d), 1.0), ((n, d), 0.02), ((m, n), 0.01)]
            ]
            x.requires_grad_()
            w.requires_grad_()
            gs = {}
            for o in ["serial", "dx_first", "dw_first"]:
                for dw in ["64x128", "64x64", "plain"]:
                    torch.compiler.reset()
                    fn = functools.partial(
                        direct_projection,
                        prepack=False,
                        fwd="projection_wide" if i != 0 else "plain",
                        dx="plain",
                        dw=dw,
                        parallel=o,
                    )
                    g = capture(fn, (x, w), y)
                    if gs:
                        validate(next(iter(gs.values())), g, x, w, y)
                    gs[o + "_" + dw] = g
            ref = (
                x.float() @ w.float().T,
                y.float() @ w.float(),
                y.float().T @ x.float(),
            )
            r = {o: [] for o in gs}
            for k in [*gs, *reversed(gs), *gs, *reversed(gs)]:
                t, _e = screen(gs[k], ref)
                r[k].append([1000 * v for v in t])
            print(
                "result",
                i,
                {
                    k: [round(statistics.median(c), 3) for c in zip(*v)]
                    for k, v in r.items()
                },
                flush=True,
            )
            out.append({"idx": i, "shape": SHAPES[i], "us": r})
            path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--forward", action="store_true")
    cli = parser.parse_args()
    if cli.forward:
        forward(cli.output)
    else:
        overlap(cli.output)
