"""Attribute fixed D512 single-call and eight-call times to graph nodes."""

import argparse
import json
import sqlite3
from pathlib import Path

import torch

from . import check_projection_bf16 as test
from .report_e32_traces import write
from .trace_projection_compact import read


def trace(reverse):
    torch.manual_seed(941)

    def draw(rows, std=1.0, grad=True):
        return (
            torch.randn(rows, 512, device="cuda")
            .mul_(std)
            .bfloat16()
            .requires_grad_(grad)
        )

    inputs = [(draw(4096), draw(512, 0.02), draw(4096, 0.01, False)) for _ in range(8)]
    arms, _ = test.capture(inputs)
    order = [
        (k, n) for n in (1, 8) for k in ("mx", "compact", "original_fit", "chosen")
    ]
    if reverse:
        order.reverse()
    for _ in range(16):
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
    return {
        "order": order,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "plans": test.CASES,
    }


def export(path):
    tiles = "Tiles2_2_2_64_64_4_independent"
    kernels = {
        "mx": ("MXFP8DualQuant", "MXFP8Gemm"),
        "compact": ("Bits", "Cooperative"),
        "original_fit": ("Bits", tiles),
        "chosen": ("Native", tiles),
    }
    with sqlite3.connect(
        path.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        rows = list(read(path, db, kernels=kernels))
    dst = path.with_suffix(".csv")
    if dst.exists():
        raise FileExistsError(dst)
    write(dst, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if args.export:
        export(args.path)
    else:
        if args.path.exists():
            raise FileExistsError(args.path)
        with torch.cuda.stream(torch.cuda.Stream()):
            info = trace(args.reverse)
        with args.path.open("x") as f:
            json.dump(info, f)
