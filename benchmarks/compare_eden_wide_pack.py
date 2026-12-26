"""Held-out 16K O training check of wide K with the corrected BF16 pack."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.fp8 import MXFP8Problem
from rtx.kernels import eden_projection as kernels

from .compare_eden_pack import paired, validate
from .compare_situ_mx import capture, screen
from .probe_eden_pack import FastPack
from .score_nvfp4_goal import score
from .tune_eden_projection import plan


def compare(*, original_only=False):
    torch.manual_seed(730)
    m, d, n = 16384, 768, 768
    x = torch.randn((m, d), device="cuda").bfloat16().requires_grad_()
    w = torch.randn((n, d), device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn((m, n), device="cuda").mul_(0.01).bfloat16()
    ref = (x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float())
    problem = MXFP8Problem(m, n, d)
    mx, mxcfg = plan("mx", 1, problem, wide=True)
    nv, nvcfg = plan("nv", 3, problem, wide=True)
    if nvcfg["k128"]:
        raise ValueError("Expected K256")
    control = capture(mx, (x, w), dy)
    original = capture(nv, (x, w), dy)
    if original_only:
        result = {
            "shape": (m, d, n),
            "mx": mxcfg,
            "nv": nvcfg,
            "pack": "original",
            "checks": [screen(g, ref)[1] for g in (control, original)],
            **paired(control, original),
        }
        result["scorecard"] = list(score("projwidebase", result))
        print(result["shape"], "original", result["speedup"], flush=True)
        return result
    calls = 0

    def factory(width, fixed):
        nonlocal calls
        calls += 1
        return FastPack(width, fixed, "bf")

    with patch.object(kernels, "PairPack", factory):
        new = capture(nv, (x, w), dy)
    if not calls:
        raise ValueError("No revised pack in graph")
    checks = [screen(g, ref)[1] for g in (control, original, new)]
    validate(original, new, x, w, dy)
    within = paired(original, new)
    names = {"mx": "original", "nv": "candidate"}
    within["ms"] = {names[k]: v for k, v in within["ms"].items()}
    within["groups"] = [[(names[k], *ts) for k, *ts in g] for g in within["groups"]]
    result = {
        "shape": (m, d, n),
        "mx": mxcfg,
        "nv": nvcfg,
        "pack": "bf",
        "exact_seeds": [711, 712, 713],
        "within_nv": within,
        "checks": checks,
        **paired(control, new),
    }
    result["scorecard"] = list(score("projwidepack", result))
    print(result["shape"], within["speedup"], result["speedup"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--original-only",
        action="store_true",
        help="Time the existing K256 implementation directly against the same MXFP8 control",
    )
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "rows": [compare(original_only=a.original_only)],
        }
        a.out.write_text(json.dumps(doc, allow_nan=False) + "\n")
