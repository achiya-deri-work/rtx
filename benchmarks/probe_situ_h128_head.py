"""Screen 257-row tied BF16 head layouts with fixed hidden states and adjoints."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from .compare_situ_published_model import settings


def heads(x, w, dy, mode, cols):
    rows = w.shape[0]
    if mode == "base":
        return x @ w.T, dy @ w, dy.T @ x
    gy = F.pad(dy, (0, cols - rows))
    if mode == "dw":
        return x @ w.T, dy @ w, (gy.T @ x)[:rows]
    weight = F.pad(w, (0, 0, 0, cols - rows))
    return (x @ weight.T)[:, :rows], gy @ weight, (gy.T @ x)[:rows]


def screen(d):
    torch.manual_seed(711)
    m = 32768

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x = rand(m, d)
    w = rand(257, d) * 0.02
    dy = rand(m, 257) / m
    ref = heads(x, w, dy, "base", 257)
    rows = []
    for mode, n in [
        ("base", 257),
        *((a, c) for a in ("dw", "full") for c in (264, 272, 288, 320, 384, 512)),
    ]:
        for _ in range(4):
            heads(x, w, dy, mode, n)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = heads(x, w, dy, mode, n)
        g.replay()
        err = [
            float((a.float() - b.float()).norm() / b.float().norm())
            for a, b in zip(y, ref, strict=True)
        ]
        exact = [torch.equal(a, b) for a, b in zip(y, ref, strict=True)]
        times = []
        for _ in range(10):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(16):
                g.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) / 16)
        rows.append({"mode": mode, "cols": n, "rel": err, "exact": exact, "ms": times})
        print(mode, n, median(times), exact, err)
    return {
        "width": d,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(768, 1024))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        r = screen(args.width)
    with args.out.open("x") as f:
        json.dump(r, f, allow_nan=False)
        f.write("\n")
