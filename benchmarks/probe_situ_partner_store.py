"""Compare partner stores on fixed registrations."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import _reuse_pack

from .compare_situ_pack_tiles import registered_tiles
from .compare_situ_step import schedules
from .situ_partner_store import variant


def trial(idx, gate):
    shape, plans = schedules(idx, wide=True)
    e, c, top, d, h = shape
    n = e * c // top
    w = d if gate else h
    torch.manual_seed(473)

    def rand(*shape):
        return torch.rand(*shape, device="cuda")

    def codes(shape, high):
        return torch.randint(high, shape, device="cuda", dtype=torch.uint8)

    data = codes((e * c, w // 2), 256)
    scales = codes((e * c, w // 16), 127).view(torch.float8_e4m3fn)
    outer = rand(1) * 0.002
    tmp = rand(e * (2 * h if gate else d), c // 16).bfloat16()
    args = [
        data,
        scales,
        outer,
        rand(128),
        tmp,
        tmp.max().float().reshape(1),
        rand(*tmp.shape),
    ]
    if not gate:
        args.append(rand(e * c))
    gt = rand(e * c, 2 * h // 16).bfloat16() if gate else rand(n, d // 16).bfloat16()
    grad = [gt, gt.max().float().reshape(1), rand(*gt.shape), rand(1)]
    plan = plans["nv"]
    tile = registered_tiles(idx)[int(not gate)]
    if not gate:
        grad.append(torch.randperm(e * c, device="cuda").view(n, top))

    def pack():
        return _reuse_pack(args, grad, e, gate, True, tile, gate and plan.reverse_x)

    graphs = {}
    buffers = {}
    for key in ("base", "v", "vs", "p", "pv", "pvs", "s"):
        with variant(key):
            pack()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                buffers[key] = pack()
            graphs[key] = graph
    for seed in (441, 442, 443):
        torch.manual_seed(seed)
        data.random_(0, 256)
        scales.view(torch.uint8).random_(0, 127)
        args[3].uniform_()
        if not gate:
            args[-1].uniform_(-1, 1)
        if seed == 443:
            data[:128].zero_()
            scales.view(torch.uint8)[128:256].zero_()
        for key, graph in graphs.items():
            for buf in buffers[key]:
                buf.view(torch.uint8).fill_(0xA5 if key == "base" else 0x5A)
            graph.replay()
            for i, (a, b) in enumerate(zip(buffers[key], buffers["base"], strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(
                        (
                            idx,
                            gate,
                            key,
                            i,
                            (a.view(torch.uint8) != b.view(torch.uint8)).sum().item(),
                        )
                    )
    rng = random.Random(712)
    records = []
    results = {key: [] for key in graphs}
    for j in range(18):
        for key in rng.sample(list(graphs), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(16):
                graphs[key].replay()
            b.record()
            if j >= 2:
                records.append((a, b, key))
    torch.cuda.synchronize()
    for a, b, key in records:
        results[key].append(a.elapsed_time(b) * 1000 / 16)
    print(
        idx,
        gate,
        tile,
        {k: round(median(v), 3) for k, v in results.items()},
        flush=True,
    )
    return {"shape": shape, "gate": gate, "tile": tile, "samples_us": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for i in a.indices:
            for gate in (True, False):
                rows.append(trial(i, gate))
                a.out.write_text(json.dumps(rows, indent=1) + "\n")
