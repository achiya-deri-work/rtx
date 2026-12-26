"""Check mixed scatter and transpose across signed zeros, scales and routes."""

import argparse
import json
from pathlib import Path

import torch

from rtx import experimental_situ_moe as moe

from . import probe_situ_slot_dy as old
from . import situ_e32_dy as new
from .probe_situ_slot_dy import BASE, study, time_graphs


def probe(idx):
    def prepare(g, inv, index, signs, out, copy, key):
        if key.startswith(("copys", "tile")):
            old.prepare(g, inv, index, signs, out, copy, key)
        else:
            new.prepare(g, inv, index, signs, out, key)

    shape = study.job.moe.config(idx)[0]
    args, ids, inv, g = study.pair.inputs(shape)
    index = ids.flatten().int()
    signs = torch.ones(128, device="cuda")
    *row, copy = moe._scatter_dy_fake(g, inv)
    out = [*row, *moe._token_dw_fake(g, index, signs, 32, 32, 16)]
    graphs = {}
    for key in [BASE, "tile_64_128_0"] + [
        f"{c}_{s}_{b}" for c in (32, 64) for s in (128, 256, 512) for b in (1, 128, 512)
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
