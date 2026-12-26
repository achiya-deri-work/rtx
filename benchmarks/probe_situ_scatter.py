"""Compare balanced H128 NVFP4 input scatter layouts with identical payloads."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import _scatter_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_scatter import Scatter


@torch.no_grad()
def screen(n, d, k):
    torch.manual_seed(711)
    x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
    inv = torch.randperm(n * k, device="cuda").view(n, k)
    eq = x.float().abs().amax(1).clamp(2**-12, 2**12).sqrt()
    outer = (eq.amax() / 1536).reshape(1)
    graphs = {}
    outputs = {}
    variants = {
        "base": Scatter(d, k),
        "w4": WarpScatter(d, k, 4, False),
        **{f"g{w}": WarpScatter(d, k, w, True) for w in (2, 4, 8)},
    }
    for label, op in variants.items():
        out = _scatter_fake(x, outer, eq, inv)
        outputs[label] = out
        launch(op, n, d, x, outer, eq, inv, *out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch(op, n, d, x, outer, eq, inv, *out)
        graphs[label] = graph
    for i in range(3):
        x.normal_()
        x[:i].zero_()
        eq.copy_(x.float().abs().amax(1).clamp(2**-12, 2**12).sqrt())
        outer.copy_(eq.amax() / 1536)
        inv.copy_(torch.randperm(n * k, device="cuda").view(n, k))
        for label, graph in graphs.items():
            graph.replay()
            for ref, val in zip(outputs["base"], outputs[label], strict=True):
                assert torch.equal(ref.view(torch.uint8), val.view(torch.uint8)), label
    order = list(graphs)
    rng = random.Random(711)
    samples = {key: [] for key in order}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(20):
        rng.shuffle(order)
        for key in order:
            g = graphs[key]
            events[0].record()
            for _ in range(64):
                g.replay()
            events[1].record()
            events[1].synchronize()
            if i >= 4:
                samples[key].append(1000 * events[0].elapsed_time(events[1]) / 64)
    p50 = {k: median(v) for k, v in samples.items()}
    print(n, d, k, p50, flush=True)
    return {"ndk": [n, d, k], "us": samples, "medians": p50}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    report = {"gpu": torch.cuda.get_device_name(), "rows": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in (
            (8192, 768, 4),
            (8192, 512, 4),
            (7680, 768, 6),
            (8192, 1024, 8),
            (2048, 512, 4),
        ):
            report["rows"].append(screen(*shape))
            a.out.write_text(json.dumps(report, allow_nan=False) + "\n")
