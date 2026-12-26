"""D512 projection dW partitioning with live, independent dX work."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_direct_projection import _direct_axes, _direct_products, _gemm
from rtx.experimental_ms_eden import _launch_paired


def probe(n):
    m, d = 8192, 512

    def make(rows, cols):
        return torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16) * 0.02

    y, x, w = make(m, n), make(m, d), make(n, d)
    qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = _direct_axes(
        y, torch.rand(m * n // 8, device="cuda"), [x, w]
    )
    dx = [qx, wt, ax, wa, fx]
    dw = [qw, xt, aw, xa, fw]
    old = "64x64" if n == d else "64x128"

    def run(tile, order):
        if order == "incumbent":
            return _direct_products(dx, dw, "plain", old, False)
        out = {}

        def left():
            out["x"] = _gemm(*dx, "plain")

        def right():
            out["w"] = _gemm(*dw, tile)

        if order == "serial":
            right()
            left()
        else:
            _launch_paired(left, right, dw, x.device)
            out["w"].record_stream(torch.cuda.current_stream())
        return out["x"], out["w"]

    cfgs = [(old, "incumbent")]
    for tile in [
        old,
        "64x128_split2",
        "64x128_split4",
        "128x128_split4",
        "128x128_split8",
        "128x128_split2",
        "64x64_split2",
    ]:
        cfgs.extend((tile, o) for o in ("serial", "parallel"))
    reference, weight = run(old, "incumbent")
    graphs = {}
    metrics = {}
    for tile, order in cfgs:
        key = f"{tile}_{order}"
        run(tile, order)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            pair = run(tile, order)
        g.replay()
        assert torch.equal(reference, pair[0])
        err = ((weight.float() - pair[1].float()).norm() / weight.float().norm()).item()
        assert err < 0.005, (key, err)
        graphs[key] = g, pair
        metrics[key] = {"relative_l2": err, "us": []}
    rng = random.Random(n)
    for _ in range(16):
        for key in rng.sample(list(graphs), len(graphs)):
            g = graphs[key][0]
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            g.replay()
            a.record()
            for _ in range(32):
                g.replay()
            b.record()
            b.synchronize()
            metrics[key]["us"].append(a.elapsed_time(b) * 1000 / 32)
    for k, v in sorted(metrics.items(), key=lambda item: median(item[1]["us"])):
        print(n, k, round(median(v["us"]), 3), flush=True)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.manual_seed(741)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = {n: probe(n) for n in (512, 1536)}
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
