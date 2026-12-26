"""Interleave flat routing price initialization, including selection and loads."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx import _routing_hard as hard
from rtx.routing import _wide_columns

CASES = (
    (4096, 32, 2),
    (4098, 36, 6),
    (8192, 64, 8),
    (15360, 60, 6),
    (30720, 60, 6),
    (16384, 96, 6),
    (4096, 128, 4),
    (8192, 128, 4),
    (16384, 128, 4),
    (32768, 128, 4),
    (65536, 128, 4),
)
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")
REPLAYS = 16


def capture(x, k, fused):
    backend, threads = (
        ("native_warp_fused", 256) if fused else ("native_warp_wide", 128)
    )

    def fn(src):
        return hard._initialize_native(src, k, 5, backend, threads)

    compiled = hard._compile_body(fn, [x])
    for _ in range(3):
        compiled(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = compiled(x)
    return graph, output


def verify(stages):
    for a, b in zip(stages["A"][1], stages["B"][1], strict=True):
        if not torch.equal(a, b):
            raise ValueError(f"Mismatch in {int((a != b).sum())} entries")


def run(reverse):
    torch.manual_seed(711)
    orders = [s.translate(str.maketrans("AB", "BA")) if reverse else s for s in ORDERS]
    rows = []
    jobs = []
    for n, e, k in CASES:
        x = torch.randn(n, e, device="cuda")
        print("Capture", n, e, k, flush=True)
        stages = {key: capture(x, k, key == "B") for key in orders[0][:2]}
        for mode in ("normal", "rounded", "zero", "scaled"):
            if mode == "rounded":
                x.round_()
            elif mode == "zero":
                x.zero_()
            elif mode == "scaled":
                x.normal_(0, 5)
            for g, _ in stages.values():
                g.replay()
            verify(stages)
        jobs.append((x, k, stages))
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for group, order in enumerate(orders):
        if group:
            time.sleep(4)
        for x, k, stages in jobs[:: (-1) ** group]:
            n, e = x.shape
            x.copy_(x.normal_().softmax(1) * k)
            for _ in range(10):
                for g, _ in stages.values():
                    g.replay()
            verify(stages)
            times = {"A": [], "B": []}
            for key in order:
                g = stages[key][0]
                start.record()
                for _ in range(REPLAYS):
                    g.replay()
                end.record()
                end.synchronize()
                times[key].append(start.elapsed_time(end) * 1000 / REPLAYS)
            verify(stages)
            speed = median(times["A"]) / median(times["B"])
            print(group, n, e, k, round(speed, 3), flush=True)
            rows.append(
                {
                    "group": group,
                    "n": n,
                    "e": e,
                    "k": k,
                    "wide": _wide_columns(n, e),
                    "us": times,
                    "speed": speed,
                }
            )
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "orders": orders,
        "replays": REPLAYS,
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f)
