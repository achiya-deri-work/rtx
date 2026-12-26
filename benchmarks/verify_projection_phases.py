"""Replay the two save policies under the packed winner's backward schedule."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from rtx.experimental_direct_projection import direct_projection

from .compare_eden_pack import validate
from .compare_projection_retention import compare
from .compare_situ_mx import capture


def check(row, reverse):
    m, d, n = row["shape"]
    torch.manual_seed(738)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    values = row["evidence"]
    packed = values["columns"]["plan"]
    base = {**packed, "prepack": False, "fwd": values["bf16"]["plan"]["fwd"]}
    graphs = {}
    for label in ("packed", "control") if reverse else ("control", "packed"):
        plan = packed if label == "packed" else base
        torch.compiler.reset()
        graphs[label] = capture(partial(direct_projection, **plan), (x, w), dy)
    seeds = validate(graphs["control"], graphs["packed"], x, w, dy)
    data = compare(graphs["control"], graphs["packed"], reverse)
    return {
        "shape": row["shape"],
        "control": base,
        "candidate": packed,
        "seeds": seeds,
        "reverse": reverse,
        **data,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for r in json.loads(a.source.read_text()):
            rows.append(check(r, a.reverse))
            a.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
