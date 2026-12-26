"""Measure inverse RoPE through rounded QKV operands on identical tensors."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx.models.decoder import RotaryEmbedding

from . import situ_h128_rotary as fast
from .compare_situ_backward import ORDERS
from .compare_situ_published_model import settings


def bench(d):
    torch.manual_seed(713)
    m = 32768

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x, w = rand(m, d), rand(3 * d, d) * 0.02
    norm = rand(2, 64)
    c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
    proj = rand(64, 512, 3 * d)
    grads = [rand(64, 512, d // 64, 64) for _ in range(3)]
    u = torch.rand(proj.numel() // 8, device="cuda")

    def run(packed):
        if packed:
            return fast.axes(proj, norm, c, s, *grads, u, x, w)
        dy, part = fast.rotary.rope.backward(proj, norm, c, s, *grads, 8)
        return [*fast.direct._direct_axes(dy.flatten(0, 1), u, [x, w]), part]

    graphs, outputs = {}, {}
    for label in "AB":
        for _ in range(3):
            run(label == "B")
        graphs[label] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[label], stream=torch.cuda.current_stream()):
            outputs[label] = run(label == "B")
        graphs[label].replay()
    assert all(
        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in zip(outputs["A"], outputs["B"], strict=True)
    )

    groups = []
    calls = 32
    for i, order in enumerate(("AB" * 4, *ORDERS)):
        if i > 1:
            time.sleep(4)
        for _ in range(6):
            graphs["A"].replay()
            graphs["B"].replay()
        times = []
        for label in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(calls):
                graphs[label].replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / calls)
        if i:
            groups.append(times)
    stats = {
        k: median(
            t
            for order, g in zip(ORDERS, groups, strict=True)
            for label, t in zip(order, g, strict=True)
            if label == k
        )
        for k in "AB"
    }
    print(d, stats)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "tokens": m,
        "width": d,
        "calls": calls,
        "orders": ORDERS,
        "groups_us": groups,
        "median_us": stats,
        "exact": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(768, 1024))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        record = bench(args.width)
    with args.out.open("x") as f:
        json.dump(record, f, allow_nan=False)
        f.write("\n")
