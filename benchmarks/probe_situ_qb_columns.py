"""Verify and measure five rounds of 32K E128 price initialization."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import torch

from .situ_qb_columns import hard, initialize


def capture(x, warps):
    init = partial(initialize, warps=warps) if warps else hard._initialize_native

    def fn(src):
        return init(src, 4, 5, "native_warp_wide", 128)

    compiled = hard._compile_body(fn, [x])
    for _ in range(3):
        compiled(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = compiled(x)
    return graph, output


def run(reverse):
    torch.manual_seed(711)
    x = torch.randn((32768, 128), device="cuda")
    keys = [0, 4, 8, 16, 32][:: -1 if reverse else 1]
    stages = {}
    for w in keys:
        print("capture", w, flush=True)
        stages[w] = capture(x, w)
    modes = ["random", "rounded", "zero", "scaled", "probability"]
    for mode in modes:
        if mode == "rounded":
            x.round_()
        if mode == "zero":
            x.zero_()
        if mode == "scaled":
            x.normal_(0, 5)
        if mode == "probability":
            x.copy_(x.normal_().softmax(1) * 4)
        for graph, _ in stages.values():
            graph.replay()
        for w, (_, values) in stages.items():
            for a, b in zip(values, stages[0][1], strict=True):
                if not torch.equal(a, b):
                    raise ValueError((mode, w, (a != b).sum()))
        print(mode, "exact", flush=True)
    data = {w: [] for w in keys}
    for i in range(25):
        x.copy_(x.normal_().softmax(1) * 4)
        for w in keys[:: (-1) ** i]:
            g = stages[w][0]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(12):
                g.replay()
            end.record()
            end.synchronize()
            if i >= 5:
                data[w].append(start.elapsed_time(end) * 1000 / 12)
        for _, values in stages.values():
            for a, b in zip(values, stages[0][1], strict=True):
                assert torch.equal(a, b)
    print({w: median(v) for w, v in data.items()}, flush=True)
    return {
        "us": data,
        "reverse": reverse,
        "tested": modes,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = run(a.reverse)
    with a.out.open("x") as f:
        json.dump(doc, f)
