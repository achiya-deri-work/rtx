"""Screen paired SiTU dX/dW pack and route-dot, with fresh aligned inputs on replay."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx.kernels.mxfp8_saved import launch

from .compare_masked_updates import order, paired
from .e32_situ_table import candidate, make_table


def run(routed, keys, reverse, matched=False):
    torch.manual_seed(641)
    m, h, c = (32768, 128, 1024) if routed else (8192, 512, 8192)
    n = m * h

    def empty(count, dtype=torch.float32):
        return torch.empty(count, dtype=dtype, device="cuda")

    dz = empty(n)
    eq = empty(m)
    pre = empty(n * 2, torch.bfloat16)
    sx, sw = empty(128), empty(128)
    z, scale = empty(n // 2, torch.uint8), empty(n // 16, torch.uint8)
    corrected = matched or routed
    table = make_table(corrected)
    graphs = {}

    def change(s):
        dz.normal_(std=s)
        pre.normal_()
        eq.uniform_(0.1, 1.2)
        sx.uniform_()
        sw.uniform_()
        z.random_(0, 256)
        scale.random_(8, 117)
        if s != 0.01:
            pre[::31] = -0.0
            dz[::11] = -0.0
            dz[::23] = 0.0
            if s == 1.0:
                pre[:65536].view(torch.int16).copy_(
                    torch.arange(-32768, 32768, device="cuda", dtype=torch.int16)
                )
                pre[:65536].nan_to_num_()

    change(0.01)
    for key in keys[::-1] if reverse else keys:
        op = candidate(
            key,
            corrected,
            "paired",
            32,
            threads=256,
            vpl=16,
            capacity=c,
            route_dot=routed,
            reuse_gate=routed,
            refine=True,
            rotation_size=16,
            wide_loads=True,
            stream_reads=True,
        )
        outputs = [
            empty(count, t)
            for count, t in [(n, torch.uint8), (n // 8, torch.bfloat16)] * 2
        ]
        if routed:
            outputs.append(empty(m))
        args = [dz, eq, pre, sx, sw, *outputs]
        if routed:
            args.extend((z, scale))
        if op.lookup:
            args.append(table)
        start = time.monotonic()
        launch(op, m, h, *args)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(6):
                launch(op, m, h, *args)
        graphs[key] = g, outputs, time.monotonic() - start
        print("built", routed, key, flush=True)
    invalid = {}
    for s in (0.0, 1.0, 1e-24, 1e-7, 1e8, 0.01):
        change(s)
        for g, out, _ in graphs.values():
            g.replay()
        for k, (_, out, _) in graphs.items():
            for i, (x, ref) in enumerate(zip(out, graphs["base"][1], strict=True)):
                a = x.view(torch.uint8)
                b = ref.view(torch.uint8)
                if not torch.equal(a, b):
                    invalid.setdefault(k, []).append([s, i, int((a != b).sum())])
    good = [k for k in keys if k not in invalid]
    print("invalid", routed, invalid, flush=True)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def measure(k):
        g = graphs[k][0]
        start.record()
        for _ in range(16):
            g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / 96

    for k in good:
        measure(k)
    rows = []
    for group in range(4):
        if group:
            time.sleep(4)
        for k in order(good, group, reverse):
            rows.append({"group": group, "key": k, "us": measure(k)})
    pairs = {k: paired(rows, "base", k, "us") for k in good}
    for k, d in pairs.items():
        print(
            "result",
            routed,
            k,
            round(median(r["us"] for r in rows if r["key"] == k), 3),
            round(d["speed"], 4),
            sum(x > 1 for x in d["groups"]),
            flush=True,
        )
    return {
        "shape": [m, h, c],
        "times": {key: g[2] for key, g in graphs.items()},
        "invalid": invalid,
        "rows": rows,
        "pairs": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--matched",
        action="store_true",
        help="Use corrected arithmetic for shared experts too",
    )
    a = p.parse_args()
    if len(set(a.keys)) != len(a.keys) or "base" in a.keys:
        p.error("Use unique candidate names, base is implicit")
    if a.out.exists():
        p.error("Use a fresh path")
    with torch.cuda.stream(torch.cuda.Stream()):
        data = {
            str(r): run(r, ["base", *a.keys], a.reverse, a.matched)
            for r in ([True, False] if a.reverse else [False, True])
        }
    with a.out.open("x") as f:
        json.dump(
            {
                "data": data,
                "matched": a.matched,
                "device": str(torch.cuda.get_device_properties(0).uuid),
                "reverse": a.reverse,
                "torch": str(torch.__version__),
            },
            f,
            allow_nan=False,
        )
