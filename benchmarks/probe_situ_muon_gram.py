"""Screen dense SiTU Muon on the individual normalized solver shapes."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from .compare_situ_published_model import settings
from .situ_muon_symmetric import symmetric


def reference(x, poly):
    if poly:
        return torch.baddbmm(x, x, x, beta=-4.775, alpha=2.0315)
    return torch.bmm(x, x.mT)


def screen(n, r, w, tall, poly):
    x = torch.randn(
        (n, w, r) if tall else (n, r, w), device="cuda", dtype=torch.bfloat16
    )
    if tall:
        x = x.mT
    x = x / torch.linalg.vector_norm(x, dim=(-1, -2), keepdim=True)
    if poly:
        x = reference(x, False)
    graphs = {}
    errors = {}
    expected = reference(x, poly)
    for k, s, v in [
        (0, 0, 0),
        (64, 2, 4),
        (64, 3, 4),
        (64, 3, 2),
        *([(32, 3, 4), (32, 4, 4)] if not poly else []),
    ]:
        tag = f"k{k}s{s}w{v}" if k else "torch"
        y = symmetric(x, poly, k, s, v) if k else reference(x, poly)
        errors[tag] = (expected != y).sum().item()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = symmetric(x, poly, k, s, v) if k else reference(x, poly)
        g.replay()
        assert errors[tag] == (expected != y).sum().item()
        graphs[tag] = (g, y)
    samples = {k: [] for k in graphs}
    for i in range(14):
        for key in list(graphs)[:: -1 if i % 2 else 1]:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(80):
                graphs[key][0].replay()
            b.record()
            b.synchronize()
            if i >= 2:
                samples[key].append(a.elapsed_time(b) * 1000 / 80)
    print(
        n,
        r,
        w,
        tall,
        poly,
        {k: (round(median(v), 2), errors[k]) for k, v in samples.items()},
        flush=True,
    )
    return {
        "shape": [n, r, w],
        "tall": tall,
        "poly": poly,
        "us": samples,
        "errors": errors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    torch.manual_seed(711)
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = [
            screen(n, r, 768, t, poly)
            for n, r, t in [
                (144, 64, False),
                (4, 768, False),
                (8, 512, False),
                (4, 512, True),
                (4, 512, False),
                (12, 512, False),
            ]
            for poly in (False, True)
        ]
    with args.out.open("x") as f:
        json.dump(
            {
                "torch": str(torch.__version__),
                "device": str(torch.cuda.get_device_properties(0).uuid),
                "rows": rows,
            },
            f,
            allow_nan=False,
        )
