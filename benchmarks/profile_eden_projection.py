"""Median CUDA kernel times on fixed-scale RHT16 output and QKV graphs."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_eden_projection import eden_projection

from .compare_situ_mx import capture, screen


def trace(g):
    f, b = g[:2]
    f.replay()
    for _ in range(8):
        b.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(16):
            b.replay()
        torch.cuda.synchronize()
    es = sorted(
        [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA],
        key=lambda e: e.time_range.start,
    )
    assert es and len(es) % 16 == 0
    n = len(es) // 16
    times = []
    for i in range(n):
        chunk = es[i::n]
        assert len({e.name for e in chunk}) == 1
        times.append(
            (
                chunk[0].name[:115],
                median(e.device_time_total for e in chunk),
                median(
                    e.time_range.start - es[j * n].time_range.start
                    for j, e in enumerate(chunk)
                ),
            )
        )
    print("trace", [(k[:48], round(t, 2)) for k, t, _ in times], flush=True)
    return times


def compare(m, d, n, peaks):
    torch.manual_seed(721)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    stats = []
    outputs = None
    tile = "64x64" if d == n == 512 else "64x128"
    configs = (
        [{"fused": fused, "tile": tile} for fused in (False, True)]
        if peaks
        else [{"tile": t} for t in ("", "64x64", "64x128")]
    )
    for cfg in configs:

        def fn(x, w, cfg=cfg):
            return eden_projection(
                x,
                w,
                packing="fixed",
                joint_dy=True,
                k128=True,
                dw_tile=cfg["tile"],
                join=peaks,
                fused_peaks=cfg.get("fused", False),
            )

        g = capture(fn, (x, w), dy)
        torch.manual_seed(631)
        ms, errs = screen(g, ref)
        if outputs is None:
            outputs = [t.clone() for t in (g[2], *g[3])]
        diff = [
            (float((t - v).float().norm() / v.float().norm()), torch.equal(t, v))
            for t, v in zip((g[2], *g[3]), outputs)
        ]
        print("row", m, d, n, cfg, ms, diff, flush=True)
        assert all(ok for _, ok in diff)
        stats.append({**cfg, "ms": ms, "errs": errs, "diff": diff, "nodes": trace(g)})
    return {"shape": (m, d, n), "stats": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--peaks", action="store_true")
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    shapes = [(8192, 768, 768), (4096, 512, 512), (8192, 1024, 1024), (4096, 512, 1536)]
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for i in args.indices:
            torch.compiler.reset()
            rows.append(compare(*shapes[i], args.peaks))
            args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
