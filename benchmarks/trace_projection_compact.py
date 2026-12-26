"""Attribute depth-one and depth-eight projections to real CUDA graph nodes."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_projection_compact as study


def trace(reverse, *, compare_control):
    def draw(n, scale, grad=True):
        return (
            torch.randn(n, 512, device="cuda")
            .mul_(scale)
            .bfloat16()
            .requires_grad_(grad)
        )

    torch.manual_seed(811)
    inputs = [
        (draw(4096, 1.0), draw(512, 0.02), draw(4096, 0.01, False)) for _ in range(8)
    ]
    sign = -1 if reverse else 1
    depths = (1, 8)[::sign]
    arms = {
        k: study.depth.capture(k, inputs, depths)
        for k in ("mx", "serial", "early")[::sign]
    }
    order = [(k, n) for n in depths for k in arms]
    for n in depths:
        study.depth.check(arms, inputs, n, 811)
    for _ in range(12):
        for k, n in order:
            arms[k][n][0].replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for k, n in order:
        with torch.cuda.nvtx.range(f"{k}/{n}"):
            for _ in range(64 // n):
                arms[k][n][0].replay()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    for n in depths:
        study.depth.check(arms, inputs, n, 812)
    return {"order": order, "reverse": reverse, "torch": str(torch.__version__)}


def read(path, db, *, kernels=None):
    meta = json.loads(path.read_bytes())
    if kernels is None:
        kernels = {
            "mx": ("MXFP8DualQuant", "MXFP8Gemm"),
            "early": ("Bits", "Cooperative"),
            "serial": ("Pack", "Cooperative"),
        }
    rows = db.execute(
        "SELECT graphId, graphNodeId,start,end,gridX,blockX,registersPerThread,dynamicSharedMemory,value FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id ORDER BY start"
    ).fetchall()
    assert len(rows) == 128 * len(meta["order"])
    for j, (k, n) in enumerate(meta["order"]):
        items = rows[128 * j : 128 * (j + 1)]
        assert len({r[0] for r in items}) == 1 and len({r[1] for r in items}) == 2 * n
        for i, (a, b) in enumerate(zip(items[::2], items[1::2], strict=True)):
            pack, product = kernels[k]
            assert pack in a[-1], a[-1]
            assert product in b[-1], b[-1]
            assert (a[1], b[1]) == (items[2 * (i % n)][1], items[2 * (i % n) + 1][1])
            yield {
                "arm": k,
                "depth": n,
                "call": i,
                "pack": a[3] - a[2],
                "gap": b[2] - a[3],
                "gemm": b[3] - b[2],
                "span": b[3] - a[2],
                "next_gap": items[2 * i + 2][2] - b[3] if i < 63 else "",
                "boundary": int(i % n == n - 1),
                "pack_grid": a[4],
                "pack_threads": a[5],
                "pack_regs": a[6],
                "math_grid": b[4],
                "math_threads": b[5],
                "math_regs": b[6],
                "math_smem": b[7],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if args.export:
        with sqlite3.connect(
            args.path.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True
        ) as db:
            rows = list(read(args.path, db))
        with args.path.with_suffix(".csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            patch.object(study.depth, "run", trace),
        ):
            result = study.run(args.reverse, (2, 2, "clamp", 6))
        with args.path.open("x") as f:
            json.dump(result, f, allow_nan=False)
