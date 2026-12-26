"""Compare legal per-product E32 schedules with exact changing inputs."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.fp4 import _packed_fp4_view

from .situ_e32_gemm import choices, compile_case, problem


def probe(role, c):
    p = problem(role, c)
    m, n, k = p.m * 32, p.n, p.k

    def payload(rows):
        return torch.empty(rows, k // 2, dtype=torch.uint8, device="cuda")

    def scales(rows):
        return torch.empty(
            rows // 128, k // 128, 1024, dtype=torch.float8_e4m3fn, device="cuda"
        )

    a, b = payload(m), payload(n * 32)
    sa, sb = scales(m), scales(n * 32)
    f = torch.empty(m if role == "dx" else 2, device="cuda")
    out = torch.empty(
        m, n, dtype=torch.float32 if role == "hidden" else torch.bfloat16, device="cuda"
    )
    args = (_packed_fp4_view(a), _packed_fp4_view(b), sa, sb, out, f)

    def change(seed):
        torch.manual_seed(seed)
        for x in (a, b):
            x.random_(0, 256)
        for x in (sa, sb):
            x.view(torch.uint8).random_(10, 63)
        f.uniform_(0.15, 0.8)

    graphs = {}
    change(826)
    for name in choices(role):
        print("compile", role, name, flush=True)
        fn = compile_case(role, c, name)
        fn(*args)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(12):
                fn(*args)
        graphs[name] = g
    for seed in (712, 713, 714):
        change(seed)
        graphs["base"].replay()
        ref = out.clone()
        assert torch.isfinite(ref).all()
        for name, g in graphs.items():
            out.fill_(float("nan"))
            g.replay()
            assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8)), (
                role,
                c,
                name,
                (ref != out).sum().item(),
            )
    samples = {k: [] for k in graphs}
    rng = random.Random(713)
    for i in range(16):
        for key in rng.sample(list(graphs), len(graphs)):
            a0, b0 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a0.record()
            for _ in range(2):
                graphs[key].replay()
            b0.record()
            b0.synchronize()
            if i >= 4:
                samples[key].append(a0.elapsed_time(b0) * 1000 / 24)
    print(
        "rank",
        role,
        sorted((round(median(v), 3), k) for k, v in samples.items()),
        flush=True,
    )
    return samples


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("slots", type=int, choices=(512, 1024))
    p.add_argument("--roles", nargs="+", default=["hidden", "down", "gate", "dx"])
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for role in a.roles:
            data = probe(role, a.slots)
            with (a.out / f"gemm{a.slots}_{role}.json").open("x") as f:
                json.dump(data, f, allow_nan=False)
