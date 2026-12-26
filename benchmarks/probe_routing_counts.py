"""Screen exact assignment counts inside warm graphs, including initialization."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx._routing_reference import assignment_loads
from rtx.experimental_routing_counts import counts


def measure(x):
    reference = assignment_loads(x, 32)
    graphs = {}
    for nt in (128, 256, 512):
        for items in (0, 1, 2, 4, 8):

            def call(nt=nt, items=items):
                return counts(x, nt, items)

            assert torch.equal(call(), reference)
            graphs[f"{nt}x{items}"] = track(call)
    graphs["scatter"] = track(lambda: assignment_loads(x, 32))
    for g, _ in graphs.values():
        g.replay()
    timings = {k: [] for k in graphs}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for turn in range(16):
        names = list(graphs)
        if turn % 4 in (1, 2):
            names.reverse()
        for k in names:
            g, out = graphs[k]
            events[0].record()
            for _ in range(8):
                g.replay()
            events[1].record()
            events[1].synchronize()
            timings[k].append(events[0].elapsed_time(events[1]) * 1000 / 256)
            assert torch.equal(out, reference)
    print(sorted((round(median(v), 3), k) for k, v in timings.items()), flush=True)
    return timings


def track(call):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(32):
            out = call()
    return graph, out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output")
    torch.manual_seed(741)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = {
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
        }
        for n in (8192, 4096, 16384):
            x = torch.rand((n, 32), device="cuda").topk(4).indices
            data[n] = measure(x)
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
