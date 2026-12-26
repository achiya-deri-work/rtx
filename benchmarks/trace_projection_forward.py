"""Trace the complete training forward, including both fresh BF16 packs."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from rtx.experimental_direct_projection import direct_projection
from rtx.fp8 import MXFP8Problem

from .compare_eden_pack import paired
from .compare_situ_mx import capture, screen
from .tune_eden_projection import plan


def run(reverse, trace):
    torch.manual_seed(722)
    graphs = {}
    report = {}
    for m, n in [(4096, 512), (8192, 512), (4096, 1536)]:
        k = 512
        shape = f"{m}x{k}x{n}"
        x = torch.randn(m, k, device="cuda").bfloat16().requires_grad_()
        w = torch.randn(n, k, device="cuda").mul_(0.02).bfloat16().requires_grad_()
        dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
        refs = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
        small = m == 4096 and n == 512
        cfg = {
            "fwd": "handoff_4" if small else "projection_wide",
            "dw": "64x64" if small else "64x128",
            "dx": "coop_3" if small else "plain",
            "parallel": "dw_first",
        }
        mx, mc = plan("mx", 1, MXFP8Problem(m, n, k))
        report[shape] = {"mx": mc, "nv": cfg, "checks": {}}
        for name, fn in [("mx", mx), ("nv", partial(direct_projection, **cfg))][
            :: -1 if reverse else 1
        ]:
            torch.compiler.reset()
            g = capture(fn, (x, w), dy)
            graphs[shape, name] = g
            report[shape]["checks"][name] = screen(g, refs)[1]
    order = list(graphs)
    if trace:
        for _ in range(100):
            for g in graphs.values():
                g[0].replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for key in order:
            with torch.cuda.nvtx.range("/".join(key)):
                for _ in range(64):
                    graphs[key][0].replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        for shape, row in report.items():
            row["timing"] = paired(graphs[shape, "mx"], graphs[shape, "nv"])
    return {
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "order": order,
        "trace": trace,
        "rows": report,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(
            json.dumps(run(a.reverse, a.trace), indent=2, allow_nan=False) + "\n"
        )
