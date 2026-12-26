"""Compare projection output tiles with the same fixed packing and weights."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
from unittest.mock import patch

import torch

from rtx.experimental_eden_projection import _pack_pair, eden_projection
from rtx.experimental_situ_eden import _product
from rtx.kernels import eden_projection as kernels

from .compare_eden_pack import choose_pack
from .compare_situ_inference import measure
from .probe_eden_pack import FastPack
from .profile_eden_projection import trace

TILES = {
    "128x128x128": ("plain", True),
    "128x128x256": ("plain", False),
    "64x128x128": ("64x128", False),
    "64x64x128": ("64x64", False),
}


def capture(x, w, variant, tile):
    count = 0

    def make(width, fixed):
        nonlocal count
        count += 1
        return FastPack(width, fixed, variant)

    def call():
        q, s, b, t, f = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        mode, k128 = TILES[tile]
        return _product(q, b, s, t, f, [], mode, 16, k128)[0]

    g = torch.cuda.CUDAGraph()
    with patch.object(
        kernels, "PairPack", make if variant != "base" else kernels.PairPack
    ):
        call()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = call()
    if variant != "base" and count != 2:
        raise ValueError("Expected both candidate packs")
    return g, y


def compare(shape, variant):
    m, d, n = shape
    x = torch.empty(m, d, device="cuda", dtype=torch.bfloat16)
    w = x.new_empty(n, d)
    graphs = {key: capture(x, w, variant, key) for key in TILES}
    for seed in (712, 713, 714):
        torch.manual_seed(seed)
        x.normal_()
        w.normal_(std=0.02)
        ref = eden_projection(x, w, packing="fixed", k128=True)
        for g, y in graphs.values():
            g.replay()
            torch.testing.assert_close(ref, y, rtol=0, atol=0)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = {key: [] for key in graphs}
    rng = Random(312)
    for i in range(20):
        for key in rng.sample(list(graphs), len(graphs)):
            start.record()
            for _ in range(96):
                graphs[key][0].replay()
            stop.record()
            stop.synchronize()
            if i >= 4:
                times[key].append(start.elapsed_time(stop) * 1000 / 96)
    p50 = {key: median(ts) for key, ts in times.items()}
    winner = min(p50, key=p50.get)
    base = next(iter(TILES))
    print(shape, variant, p50, flush=True)
    row = {
        "shape": shape,
        "variant": variant,
        "us": times,
        "p50": p50,
        "winner": winner,
    }
    if winner != base:
        row["held_out"] = measure({"A": graphs[base][0], "B": graphs[winner][0]}, 96)
    row["nodes"] = {
        key: trace((graphs[key][0],) * 2) for key in dict.fromkeys((base, winner))
    }
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--pack", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    probe = json.loads(a.pack.read_text()) if a.pack else None
    doc = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": []}
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for shape in (
            (4096, 512, 512),
            (4096, 512, 1536),
            (8192, 768, 768),
            (16384, 768, 768),
        ):
            variant = choose_pack(probe, shape) if probe else "base"
            doc["rows"].append(compare(shape, variant))
            a.out.write_text(json.dumps(doc, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
