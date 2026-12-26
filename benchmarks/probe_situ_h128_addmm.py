"""Isolate the BF16 tied-gradient addmm from input alignment on CUDA Graph replay."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from .compare_situ_backward import ORDERS
from .compare_situ_published_model import settings


def bench(d):
    torch.manual_seed(711)
    x = torch.randn((32768, d), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((32768, 257), device="cuda", dtype=torch.bfloat16) / 32768
    skip = torch.randn((257, d), device="cuda", dtype=torch.bfloat16) * 0.001
    padded = torch.nn.functional.pad(dy, (0, 15))

    def product(n, combined):
        t = dy if n == 257 else padded
        if combined:
            return torch.addmm(skip, t.T, x)
        return (t.T @ x)[:257] + skip

    paths = [(257, True), (257, False), (272, False)]
    graphs = []
    errors = []
    ref = torch.addmm(skip.float(), dy.float().T, x.float())
    for n, beta in paths:
        for _ in range(3):
            product(n, beta)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            r = product(n, beta)
        graphs.append(g)
        g.replay()
        errors.append(float((r.float() - ref).norm() / ref.norm()))
    groups = []
    for idx, order in enumerate(ORDERS):
        if idx:
            time.sleep(4)
        group = [[] for _ in paths]
        # Projecting this ordering onto any pair gives the archived ABBA pattern.
        sequence = list(range(3)) if order[0] == "A" else list(reversed(range(3)))
        for i in sequence + sequence[::-1] + sequence[::-1] + sequence:
            g = graphs[i]
            for _ in range(4):
                g.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(24):
                g.replay()
            end.record()
            end.synchronize()
            group[i].append(start.elapsed_time(end) * 1000 / 24)
        groups.append(group)
    print([median(t for group in groups for t in group[i]) for i in range(3)], errors)
    return {
        "width": d,
        "paths": paths,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "groups_us": groups,
        "relative_errors": errors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(768, 1024))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        record = bench(args.width)
    with args.out.open("x") as f:
        json.dump(record, f, allow_nan=False)
        f.write("\n")
