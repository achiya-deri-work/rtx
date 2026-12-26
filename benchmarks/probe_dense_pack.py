"""Byte-exact SiTU preparation alternatives with six live packed outputs."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from rtx import experimental_situ_eden as eden


def separate(x, gu, down, r, ones, f):
    rg, rd = ones.split((gu.shape[0], down.shape[0]))
    return (
        *eden._prepare(x, [f[:1], r], "linear_native_row"),
        *eden._prepare(gu, [f[1:2], rg], "linear_gu_row"),
        *eden._prepare(down, [f[3:], rd], "linear_down_row"),
    )


def joined(x, gu, down, r, ones, f, warps, weight_first):
    grid = ("w" if weight_first else "x") + str(warps)
    return eden._pack_grid(x, gu, down, r, ones, f, grid)


def probe(m, k, h):
    torch.manual_seed(311)
    args = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((m, k), (2 * h, k), (k, h))
    ]
    r, ones, f = eden._peaks(*args, 0.5, True)
    inputs = (*args, r, ones, f)
    graphs = {}
    for w, first in [(0, False)] + [
        (w, first) for w in (4, 8, 2, 16) for first in (False, True)
    ]:
        tag = "base" if not w else f"{w}_{int(first)}"
        t = perf_counter()

        def fn(w=w, first=first):
            return joined(*inputs, w, first) if w else separate(*inputs)

        fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            out = fn()
        graphs[tag] = (g, out, perf_counter() - t)
    for alpha in (0.0, 1.0, 0.5):
        for a in args:
            a.normal_()
            a[::11].zero_()
            a[1::13].mul_(17)
        for dst, src in zip((r, ones, f), eden._peaks(*args, alpha, True), strict=True):
            dst.copy_(src)
        for tag, (g, out, _) in graphs.items():
            for t in out:
                t.view(torch.uint8).fill_(27 if tag == "base" else 121)
            g.replay()
            for i, (a, b) in enumerate(zip(out, graphs["base"][1], strict=True)):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                    tag,
                    alpha,
                    i,
                )
    rng = random.Random(215)
    times = {k: [] for k in graphs}
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for j in range(28):
        for name in rng.sample(list(graphs), len(graphs)):
            g = graphs[name][0]
            g.replay()
            a.record()
            for _ in range(32):
                g.replay()
            b.record()
            b.synchronize()
            if j >= 4:
                times[name].append(a.elapsed_time(b) * 1000 / 32)
    print(
        m, k, h, sorted((round(median(v), 3), k) for k, v in times.items()), flush=True
    )
    return {
        "shape": [m, k, h],
        "us": times,
        "setup": {k: v[2] for k, v in graphs.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = [
            probe(*s)
            for s in [
                (8192, 512, 1280),
                (8192, 1024, 2560),
                (4096, 512, 1280),
                (8192, 512, 512),
                (16384, 768, 2048),
            ]
        ]
    with a.out.open("x") as f:
        json.dump(
            {
                "device": str(torch.cuda.get_device_properties(0).uuid),
                "torch": str(torch.__version__),
                "rows": rows,
            },
            f,
            allow_nan=False,
        )
