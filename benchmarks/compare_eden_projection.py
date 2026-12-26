"""Projection-only first screen. Include all dynamic packs and training RNG."""

import argparse
import json
from pathlib import Path

import torch

from rtx.experimental_eden_projection import eden_projection
from rtx.fp8 import mxfp8_linear

from .compare_situ_mx import capture, measure, screen, speed


def compare(m, d, n, packing, joint_dy=False):
    torch.manual_seed(721)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    arms = {}
    trials = {}
    for key, fn in (
        ("mx", lambda x, w: mxfp8_linear(x, w, autotune=False)),
        ("nv", lambda x, w: eden_projection(x, w, packing=packing, joint_dy=joint_dy)),
    ):
        g = capture(fn, (x, w), dy)
        ms, scores = screen(g, ref)
        print((m, d, n), key, ms, scores, flush=True)
        arms[key] = g
        trials[key] = {"ms": ms, "cosine_rel_l2": scores}
    pair = measure(arms, ("mx", "nv"), 12)
    ratios, sp = speed(pair["groups"])
    print("projection", (m, d, n), sp, flush=True)
    return {
        "shape": [m, d, n],
        "trials": trials,
        "ratios": ratios,
        "speedup": sp,
        **pair,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument(
        "--packing", choices=("separate", "joint", "fixed"), default="separate"
    )
    p.add_argument("--joint-dy", action="store_true")
    a = p.parse_args()
    shapes = [
        (m, d, n)
        for m, d in ((8192, 768), (4096, 512), (8192, 1024), (15360, 768), (8192, 2048))
        for n in (3 * d, d)
    ]
    doc = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": []}
    doc["joint_dy"] = a.joint_dy
    doc["packing"] = a.packing
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices or range(len(shapes)):
            torch.compiler.reset()
            doc["rows"].append(compare(*shapes[i], a.packing, a.joint_dy))
            a.output.write_text(json.dumps(doc, allow_nan=False) + "\n")
