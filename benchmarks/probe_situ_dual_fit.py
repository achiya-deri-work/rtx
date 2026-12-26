"""Check both weight orientations and time the combined production grid."""

import argparse
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx import experimental_situ_step as step
from rtx.kernels import situ_grouped_scatter as scatter
from rtx.kernels import situ_square_weights as square

from .compare_situ_publish import summaries


def run(idx, names, reverse):
    e, d, k, n = [
        (128, 768, 4, 8192),
        (64, 1024, 8, 4096),
        (32, 512, 4, 4096),
        (32, 512, 4, 8192),
    ][idx]
    torch.manual_seed(1221)
    g, w, x = [
        torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        for shape in [(e, 256, d), (e, d, 128), (n, d)]
    ]
    inv = torch.randperm(n * k, device="cuda").view(n, k)
    r, f = step._published_peaks(x, *summaries([g, w]), e, True)

    def capture(name):
        cls = square.StreamingSquareWeights
        token = scatter.WarpScatter
        if name != "base":
            from .situ_dual_fit import METHODS, SCATTER

            token = SCATTER.get(name, token)

            cls = METHODS[name]

        def call():
            return step._published_grid(
                x, g, w, r, f, inv, 0, 384 if d == 768 else 0, True
            )

        with (
            patch.object(square, "StreamingSquareWeights", cls),
            patch.object(scatter, "WarpScatter", token),
        ):
            call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = call()
        return graph, out

    order = ["base", *names]
    if reverse:
        order.reverse()
    graphs = {name: capture(name) for name in order}

    def check():
        for graph, _ in graphs.values():
            graph.replay()
        for key, (_, out) in graphs.items():
            for j, (a, b) in enumerate(zip(out, graphs["base"][1], strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(
                        (
                            key,
                            j,
                            int((a.view(torch.uint8) != b.view(torch.uint8)).sum()),
                        )
                    )

    check()
    ms = {key: [] for key in order}
    ev, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for it in range(20):
        for key in order[:: (-1) ** it]:
            graph = graphs[key][0]
            ev.record()
            for _ in range(24):
                graph.replay()
            stop.record()
            stop.synchronize()
            if it >= 4:
                ms[key].append(ev.elapsed_time(stop) * 1000 / 24)
    print(idx, {key: round(median(val), 2) for key, val in ms.items()}, flush=True)
    for scale in (0.0, 1e-12, 0.018, 2.0):
        g.normal_().mul_(scale)
        w.normal_().mul_(scale)
        x.normal_().mul_(scale)
        inv.copy_(torch.randperm(n * k, device="cuda").view(n, k))
        new = step._published_peaks(x, *summaries([g, w]), e, True)
        r.copy_(new[0])
        f.copy_(new[1])
        check()
    return {
        "shape": [e, d, k, n],
        "us": ms,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="*")
    p.add_argument("--shapes", type=int, nargs="+", default=[0])
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [run(i, a.names, a.reverse) for i in a.shapes]
    with a.out.open("x") as f:
        json.dump(results, f)
