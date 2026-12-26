"""Record D512 projection pack, TMA mainloop and inter-graph intervals."""

import argparse
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_projection_slots as job
from . import trace_projection_compact as original
from .report_e32_traces import write


def export(path):
    choice = json.loads(path.read_bytes())["choice"]
    kernels = {
        "mx": ("MXFP8DualQuant", "MXFP8Gemm"),
        "serial": ("Bits", "Cooperative"),
        "early": ("Bits", "Tiles" + "_".join(map(str, choice))),
    }
    uri = path.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        rows = list(original.read(path, db, kernels=kernels))
    dst = path.with_suffix(".csv")
    if dst.exists():
        raise FileExistsError(dst)
    write(dst, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.path)
    else:
        if args.path.exists():
            raise FileExistsError(args.path)
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            patch.object(job.depth, "run", original.trace),
        ):
            meta = job.run(args.screen, args.reverse)
        with args.path.open("x") as f:
            json.dump(meta, f, allow_nan=False)
