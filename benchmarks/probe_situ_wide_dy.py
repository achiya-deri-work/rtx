"""Compare gradient scatter variants on the same payloads, scales and copies."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import _scatter_dy_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_scatter_dy import ScatterRow

from .compare_situ_mx import cases
from .situ_wide_dy import Packed, Wide


def ops(d, k, cast):
    yield "base", ScatterRow(d, k, cast)
    for group in (2, 4):
        yield f"packed{group}", Packed(d, k, cast, group=group)
    for size in (8, 16):
        if d % (32 * size):
            continue
        for refine in [False, True] if size == 16 else [False]:
            for wide in [True, False] if cast else [False]:
                for threads in (64, 128):
                    yield (
                        f"v{size}_r{int(refine)}_w{int(wide)}_{threads}",
                        Wide(d, k, cast, threads, size, refine, wide),
                    )


def probe(idx, cast):
    e, c, k, d, h = cases("moe")[idx][0]
    n = e * c // k
    torch.manual_seed(821)
    g = torch.randn(
        n, d, dtype=torch.float32 if cast else torch.bfloat16, device="cuda"
    )
    inv = torch.randperm(n * k, device="cuda").reshape(n, k)
    out = _scatter_dy_fake(g, inv)
    ref = _scatter_dy_fake(g, inv)
    graphs = {}
    for key, op in ops(d, k, cast):
        dst = ref if key == "base" else out
        launch(op, n, d, g, inv, *dst)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch(op, n, d, g, inv, *dst)
        graphs[key] = graph
    for i, std in enumerate((0, 1e-26, 1e12, 0.01)):
        inv.copy_(torch.randperm(n * k, device="cuda").reshape(n, k))
        g.normal_(std=std)
        g[::16, ::8] = 0
        for key, graph in graphs.items():
            for t in out:
                t.view(torch.uint8).fill_(165)
            graph.replay()
            if key != "base":
                for j, (a, b) in enumerate(zip(out, ref, strict=True)):
                    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        raise ValueError((idx, key, i, j, (a != b).sum().item()))
    rng = random.Random(611)
    events = []
    samples = {key: [] for key in graphs}
    for i in range(14):
        for key in rng.sample(list(graphs), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(24):
                graphs[key].replay()
            b.record()
            if i >= 2:
                events.append((key, a, b))
    torch.cuda.synchronize()
    for key, a, b in events:
        samples[key].append(a.elapsed_time(b) * 1000 / 24)
    best = sorted((round(median(t), 3), k) for k, t in samples.items())
    print(idx, cast, median(samples["base"]), best[:3], flush=True)
    return {"cast": cast, "shape": [e, c, k, d, h], "samples_us": samples}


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
            for cast in (True, False):
                rows.append(probe(i, cast))
            a.out.write_text(json.dumps(rows, indent=1) + "\n")
