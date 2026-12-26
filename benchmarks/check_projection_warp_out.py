"""Pin the eight-call D512 schedule at both depths, and isolate the epilogue."""

import argparse
import json
import sqlite3
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_projection_warp_out as probe
from . import trace_projection_bf16 as trace

test = trace.test
WIN = (2, 2, 2, 16, 1, "error", 12)
CASES = {
    "compact": probe.BASE,
    "original_fit": (*WIN[:-2], "clamp", 6),
    "ring": (*probe.BASE[:-2], "error", 12),
    "chosen": WIN,
}


def sources():
    return {
        **probe.sources(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, trace.__file__, test.__file__))
        },
    }


def export(path):
    kernels = {
        "mx": ("MXFP8DualQuant", "MXFP8Gemm"),
        "compact": ("Bits", "Cooperative"),
        "original_fit": ("Bits", "WarpOut16x1"),
        "chosen": ("Native", "WarpOut16x1"),
    }
    with sqlite3.connect(
        path.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        rows = list(trace.read(path, db, kernels=kernels))
    out = path.with_suffix(".csv")
    if out.exists():
        raise FileExistsError(out)
    trace.write(out, rows)


def run(reverse, profile):
    src = sources()
    with (
        patch.object(test, "CASES", CASES),
        patch.object(test.study, "product", probe.product),
        patch.object(test.study, "sources", lambda: src),
    ):
        if profile:
            return dict(trace.trace(reverse), sources=src)
        results = test.run(reverse)
    results["diagnostic"]["metadata"]["command"] = (
        "python -P -m benchmarks.check_projection_warp_out"
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if args.export:
        export(args.out)
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        with torch.cuda.stream(torch.cuda.Stream()):
            record = run(args.reverse, args.trace)
        with args.out.open("x") as f:
            json.dump(record, f, allow_nan=False)
