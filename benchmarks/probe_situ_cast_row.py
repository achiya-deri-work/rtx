"""Check exact unrotated row casting with full, narrow and 256-bit loads."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import _row_and_cast, _row_and_cast_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import CastRow

from .situ_cast_row import WideCastRow


def candidates():
    yield CastRow(0)
    for vpl, refine in ((8, False), (16, False), (16, True)):
        for wide in (False, True):
            for t in (64, 128, 256):
                yield WideCastRow(vpl, refine, t, wide)


def trial(n, d):
    torch.manual_seed(461)
    g = torch.empty((n, d), device="cuda")
    signs = torch.rand(128, device="cuda")
    graphs = []
    out = _row_and_cast_fake(g, signs, 0)
    for op in candidates():
        launch(op, n, d, g, signs, *out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch(op, n, d, g, signs, *out)
        graphs.append(graph)
    for scale in (0, 1e-27, 1.0, 1e13, 0.01):
        g.normal_(std=scale)
        g[0].zero_()
        g[1, ::16] = 0
        expected = _row_and_cast(g, signs, 0)
        for i, graph in enumerate(graphs):
            for buf in out:
                buf.view(torch.uint8).fill_(0xA5)
            graph.replay()
            for j, (u, v) in enumerate(zip(out, expected, strict=True)):
                if not torch.equal(u.view(torch.uint8), v.view(torch.uint8)):
                    raise ValueError((n, d, scale, i, j, (u != v).sum().item()))
    rng = random.Random(84)
    events = []
    results = [{"op": asdict(op), "samples_us": []} for op in candidates()]
    for j in range(12):
        for i in rng.sample(range(len(graphs)), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(32):
                graphs[i].replay()
            b.record()
            if j >= 2:
                events.append((a, b, i))
    torch.cuda.synchronize()
    for a, b, i in events:
        results[i]["samples_us"].append(a.elapsed_time(b) * 1000 / 32)
    for row in results:
        row["median_us"] = median(row["samples_us"])
    win = min(results, key=lambda row: row["median_us"])
    print(n, d, results[0]["median_us"], win["op"], win["median_us"], flush=True)
    return {"n": n, "d": d, "trials": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [
            trial(n, d)
            for n, d in [
                (4096, 512),
                (8192, 512),
                (7680, 768),
                (4096, 1024),
                (8192, 768),
                (32768, 512),
            ]
        ]
    a.out.write_text(json.dumps(results, indent=1) + "\n")
