"""Replay two dY operands with changed data, routes and signs."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx import experimental_situ_moe as moe

from . import compare_situ_compact_banks as study
from .situ_slot_dy import prepare

BASE = "copys_64_256_0"


def time_graphs(graphs, pressure):
    trash = torch.empty(128 * 1024**2, dtype=torch.uint8, device="cuda")
    rng = random.Random(917)
    events = []
    samples = {key: [] for key in graphs}
    for i in range(32):
        for key in rng.sample(list(graphs), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            if pressure:
                trash.zero_()
            a.record()
            for _ in range(1 if pressure else 24):
                graphs[key].replay()
            b.record()
            if i >= 8:
                events.append((key, a, b))
    torch.cuda.synchronize()
    for key, a, b in events:
        samples[key].append(a.elapsed_time(b) * 1000 / (1 if pressure else 24))
    print(
        "pressure",
        pressure,
        median(samples[BASE]),
        sorted((round(median(t), 3), k) for k, t in samples.items())[:7],
    )
    return samples


def probe(idx):
    shape = study.job.moe.config(idx)[0]
    args, ids, inv, g = study.pair.inputs(shape)
    index = ids.flatten().int()
    signs = torch.ones(128, device="cuda")
    *row, copy = moe._scatter_dy_fake(g, inv)
    out = [*row, *moe._token_dw_fake(g, index, signs, 32, 32, 16)]
    graphs = {}
    for key in ["slot"] + [
        f"{k}_{c}_{t}_{s}"
        for k in ("copys", "direct", "directs", "reverse", "row", "tile")
        for c, t in ((64, 256), (64, 128), (32, 128))
        for s in (0, 64, 128)
    ]:
        prepare(g, inv, index, signs, out, copy, key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            prepare(g, inv, index, signs, out, copy, key)
        graphs[key] = graph
    for std in (0, 1e-26, 1e-3, 1.0, 1e12):
        study.change(shape, ids, inv, args, g)
        index.copy_(ids.flatten())
        signs.bernoulli_().mul_(2).sub_(1)
        g.normal_(std=std)
        g[::6, ::12] = -0.0
        *ref, tmp = moe._scatter_dy(g, inv, True)
        ref.extend(moe._token_dw(tmp, index, signs, 32, 32, 16, 16, True))
        for key, graph in graphs.items():
            for v in out:
                v.view(torch.uint8).fill_(165)
            graph.replay()
            for j, (a, b) in enumerate(zip(out, ref, strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError((key, std, j, (a != b).sum().item()))
    print("exact", len(graphs), shape)
    _, initial, initial_inv, _ = study.pair.inputs(shape)
    inv.copy_(initial_inv)
    index.copy_(initial.flatten())
    g.normal_(std=0.01)
    return {
        "shape": shape,
        "board": study.job.perf.job.board(),
        "warm": time_graphs(graphs, False),
        "pressure": time_graphs(graphs, True),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("idx", type=int, choices=(0, 5))
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = probe(a.idx)
        with a.out.open("x") as f:
            json.dump(data, f, allow_nan=False)
