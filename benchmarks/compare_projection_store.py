"""Paired training precision and performance for forward-only independent stores."""

import argparse
import json
from pathlib import Path

import torch

from rtx.experimental_eden_projection import eden_projection
from rtx.fp8 import MXFP8Problem

from .compare_eden_pack import paired, validate
from .compare_situ_mx import capture, screen
from .tune_eden_projection import plan


def compare(reverse=False):
    torch.manual_seed(730)
    m, d, n = 16384, 768, 768
    x = torch.randn((m, d), device="cuda").bfloat16().requires_grad_()
    w = torch.randn((n, d), device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn((m, n), device="cuda").mul_(0.01).bfloat16()
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    problem = MXFP8Problem(m, n, d)
    mx, mxcfg = plan("mx", 1, problem)
    nv, cfg = plan("nv", 3, problem, wide=True)
    current = dict(cfg, wide_store=True)
    control = capture(mx, (x, w), dy)

    def candidate(a, b):
        return eden_projection(a, b, **current)

    arms = [nv, candidate]
    if reverse:
        arms.reverse()
    graphs = {fn: capture(fn, (x, w), dy) for fn in arms}
    base, trial = graphs[nv], graphs[candidate]
    checks = [screen(g, ref)[1] for g in (control, base, trial)]
    validate(base, trial, x, w, dy)
    incumbent = paired(base, trial)
    result = paired(control, trial)
    print(incumbent["speedup"], result["speedup"], flush=True)
    return dict(
        shape=(m, d, n),
        mx=mxcfg,
        nv=current,
        reverse=reverse,
        checks=checks,
        incumbent=incumbent,
        **result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output file")
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "rows": [compare(args.reverse)],
        }
    args.out.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
