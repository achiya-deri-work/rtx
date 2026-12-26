"""Bytewise check dY payloads and both sets of MS-EDEN scales before timing."""

import argparse
import json
from pathlib import Path

import torch

from . import profile_situ_e32_floor as study
from . import situ_floor_dy as kernel
from .probe_situ_slot_dy import BASE, time_graphs
from .situ_slot_dy import fake


def run(idx):
    s = study.prior
    shape = s.trial.screen.trace.transfer.CASES[idx]
    _args, ids, inv, g = s.base.pub.inputs(shape)
    index = ids.flatten().int()
    signs = torch.ones(128, device="cuda")
    ref = fake(g, inv, index, signs, "tile")
    out = [torch.empty_like(t) for t in ref]
    graphs = {}
    keys = [
        "current",
        "safe128",
        "safe256",
        *[
            f"{k}_{c}_0"
            for k in ("basic", "safe", "fast", "pair")
            for c in (16, 32, 64, 128)
        ],
        "safe_64_128",
        "safe_64_256",
        "current/2",
        "current/4",
        "safe128/4",
    ]
    for key in keys:
        print(key, g.shape, g.dtype, flush=True)
        dst = ref if key == "current" else out
        kernel.prepare(g, inv, index, signs, dst, key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            kernel.prepare(g, inv, index, signs, dst, key)
        graphs[BASE if key == "current" else key] = graph
    cases = (0.0, 1e-26, 1e-3, 1.0, 1e12)
    for i, std in enumerate(cases):
        torch.manual_seed(971 + i)
        order = torch.randperm(index.numel(), device=g.device)
        inv.copy_(order.view_as(inv))
        index.copy_(order.argsort() // 4)
        signs.uniform_()
        g.normal_(std=std)
        g[::6, ::12] = -0.0
        if i == 2:
            g[::5] = 0
            index[::17] = -1
        for name, graph in graphs.items():
            for v in out:
                v.view(torch.uint8).fill_(165)
            graph.replay()
            if name != BASE:
                for j, (a, b) in enumerate(zip(ref, out, strict=True)):
                    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        raise ValueError((name, j, std, (a != b).sum().item()))
    print("matched", len(graphs), flush=True)
    _, ids, original, _ = s.base.pub.inputs(shape)
    index.copy_(ids.flatten())
    inv.copy_(original)
    samples = {}
    for name, period in [("ordinary", 0), ("sparse", 11)]:
        g.normal_(std=0.01)
        if period:
            g[::period] = 0
        for policy, pressure in [("warm", False), ("pressure", True)]:
            vals = time_graphs(graphs, pressure)
            vals["current"] = vals.pop(BASE)
            samples[f"{name}_{policy}"] = vals
    return {
        "shape": shape,
        "samples": samples,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "checks": cases,
        "driver": s.signature(Path(__file__)),
        "kernel": s.signature(Path(kernel.__file__)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true", help="Use the 8K transfer shape")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = run(0 if a.reverse else 5)
    with a.out.open("x") as f:
        json.dump(doc, f, allow_nan=False)
