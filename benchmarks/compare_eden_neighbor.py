"""Measure fuller scale search inside the trained D768 QKV projection."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from rtx.fp8 import MXFP8Problem

from .compare_eden_pack import paired
from .compare_situ_mx import capture, screen
from .eden_neighbor import ARMS, intervention
from .tune_eden_projection import plan


def measure(path):
    m, d, n = 8192, 768, 2304
    torch.manual_seed(731)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = (torch.randn(n, d, device="cuda") * 0.02).bfloat16().requires_grad_()
    dy = (torch.randn(m, n, device="cuda") * 0.01).bfloat16()
    ref = (x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float())
    prob = MXFP8Problem(m, n, d)
    mx, cfg = plan("mx", 1, prob)
    nv, other = plan("nv", 3, prob)
    a = capture(mx, (x, w), dy)
    out = {
        "mx": cfg,
        "nv": other,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "control": screen(a, ref)[1],
        "rows": [],
    }
    base = None
    for mode in ("original", *ARMS):
        with intervention(mode) if mode != "original" else nullcontext():
            torch.compiler.reset()
            b = capture(nv, (x, w), dy)
        torch.manual_seed(711)
        check = screen(b, ref)[1]
        if mode == "original":
            base = b
        elif torch.equal(b[2], base[2]):
            raise ValueError("Intervention missing")
        for seed in (711, 712, 713):
            torch.manual_seed(seed)
            start = torch.cuda.get_rng_state()
            b[0].replay()
            if not torch.equal(start, torch.cuda.get_rng_state()):
                raise ValueError("Unexpected forward draws")
            b[1].replay()
            state = torch.cuda.get_rng_state()
            dx, dw = [g.clone() for g in b[3]]
            b[0].replay()
            b[1].replay()
            if any(torch.equal(g, p) for g, p in zip(b[3], (dx, dw), strict=True)):
                raise ValueError("Repeated stochastic rounding")
            torch.cuda.set_rng_state(start)
            b[0].replay()
            b[1].replay()
            if not torch.equal(torch.cuda.get_rng_state(), state):
                raise ValueError("Changed draw count")
            for g, p in zip(b[3], (dx, dw), strict=True):
                torch.testing.assert_close(g, p, rtol=0, atol=0)
        pair = paired(a, b)
        groups = [
            sum(g[i] >= cut for g in pair["ratios"])
            for i, cut in enumerate((1.35, 1.20))
        ]
        out["rows"].append(
            dict(shape=(m, d, n), mode=mode, cosine_error=check, passing=groups, **pair)
        )
        print(mode, check, pair["speedup"], groups, flush=True)
        path.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.path.exists():
        raise FileExistsError(args.path)
    with torch.cuda.stream(torch.cuda.Stream()):
        measure(args.path)
