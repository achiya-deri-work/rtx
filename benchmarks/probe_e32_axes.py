"""Graph replay for direct projection backward operands on varied dynamic data."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx._eden_dx_fit import _axes

from .compare_masked_updates import order, paired
from .e32_axes import schedule


def trial(n, keys, reverse, *, m=8192, d=512, sparse, depth=6, repeats=24):
    torch.manual_seed(741)
    x, w, y = (
        torch.randn(s, device="cuda", dtype=torch.bfloat16)
        for s in ((m, d), (n, d), (m, n))
    )
    seeds = torch.tensor([741, 5277], device="cuda", dtype=torch.int64)
    args = (y, seeds, [x, w], n == 3 * d, 1)
    graphs = {}
    for key in keys[::-1] if reverse else keys:
        with schedule(key):
            _axes(*args)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(depth):
                    out = _axes(*args)
            assert len(out) == 10
            graphs[key] = g, out

    def validate():
        for g, outputs in graphs.values():
            for t in outputs:
                t.view(torch.uint8).fill_(253)
            g.replay()
        for k, (g, out) in graphs.items():
            for i, (t, r) in enumerate(zip(out, graphs["base"][1], strict=True)):
                if not torch.equal(t.view(torch.uint8), r.view(torch.uint8)):
                    raise AssertionError(
                        (
                            n,
                            k,
                            i,
                            int((t.view(torch.uint8) != r.view(torch.uint8)).sum()),
                        )
                    )

    for j, std in enumerate((0.0, 1.0, 1e-7, 1e8, 0.01)):
        x.normal_(std=std)
        w.normal_(std=std / 50)
        y.normal_(std=std)
        if j != 4:
            y[:, ::11] = -0.0
            y[::13] = 0.0
            x[::5] = 0.0
            w[::9] = -0.0
        seeds.random_()
        validate()
    if sparse:
        y[::7] = 0
        y[:, ::31] = 0
        validate()
    print("checked", n, sparse, keys, flush=True)
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )

    def measure(k):
        g = graphs[k][0]
        start.record()
        for _ in range(repeats):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / (repeats * depth)

    for k in keys:
        measure(k)
    records = []
    for group in range(4):
        if group:
            time.sleep(4)
        for key in order(keys, group, reverse):
            records.append({"group": group, "key": key, "event_ms": measure(key)})
    validate()
    pairs = {k: paired(records, "base", k, "event_ms") for k in keys}
    for k, v in pairs.items():
        us = 1000 * median(r["event_ms"] for r in records if r["key"] == k)
        print(
            n,
            k,
            round(us, 3),
            round(v["speed"], 4),
            sum(g > 1 for g in v["groups"]),
            flush=True,
        )
    return {
        "m": m,
        "n": n,
        "d": d,
        "sparse": sparse,
        "depth": depth,
        "repeats": repeats,
        "rows": records,
        "pairs": pairs,
        "reverse": reverse,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    keys = ["base", *a.keys]
    if a.out.exists() or len(set(keys)) != len(keys):
        p.error("Choose a new output and unique candidates")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        result = {
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "trials": [
                trial(n, keys, a.reverse, sparse=sparse)
                for n in ((1536, 512) if a.reverse else (512, 1536))
                for sparse in (a.reverse, not a.reverse)
            ],
        }
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
