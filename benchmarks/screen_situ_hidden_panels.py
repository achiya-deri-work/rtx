"""Byte checks and paired timings of hidden GEMM and SiTU derivative panels."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from .compare_situ_published_model import settings
from .situ_hidden_panels import nv, panel


def inputs(tokens, routed):
    m, h, e = (tokens * 4, 128, 128) if routed else (tokens, 512, 1)
    torch.manual_seed(711)

    def q(r, c):
        return torch.randint(256, (r, c // 2), device="cuda", dtype=torch.uint8)

    def sc(r, c):
        return torch.randint(
            32, 64, (r, c // 16), device="cuda", dtype=torch.uint8
        ).view(torch.float8_e4m3fn)

    def rand(*s):
        return torch.randn(s, device="cuda")

    aux = [
        rand(m),
        rand(m, 2 * h).bfloat16(),
        torch.rand(128, device="cuda"),
        torch.rand(128, device="cuda"),
    ]
    if routed:
        aux.extend([q(m, h), sc(m, h)])
    return (
        q(m, 768),
        q(e * h, 768),
        sc(m, 768),
        sc(e * h, 768),
        torch.tensor([0.0001, 0.01], device="cuda"),
        aux,
    )


def variants(m, routed):
    for rows in (
        [m, 65536, 32768, 16384, 8192] if routed else [m, 16384, 8192, 4096, 2048]
    ):
        for c, s in (
            [(True, True), (True, False)]
            if routed
            else [(False, False), (True, False), (True, True)]
        ):
            yield (rows, c, s)


def compare(tokens, routed):
    data = inputs(tokens, routed)
    e = 128 if routed else 1
    mode = "adjoint_paired_stream" if routed else "adjoint_paired_wide"

    def run(p):
        if p is None:
            return nv._product(*data, mode, 16, False, e, 16, routed)
        return panel(*data, e, *p)

    m = data[0].shape[0]

    def capture(p):
        run(p)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run(p)
        return graph, out

    gs = {}
    aux = data[-1]
    saved = [t.clone() for t in (data[0], aux[1], aux[0])]
    for p in [None, *variants(m, routed)]:
        g, out = capture(p)
        g.replay()
        if p is None:
            base = out
        else:
            check(out, base, p)
        gs[p] = (g, out)
    data[0][::3] = 0
    aux[1][1::7] = 0
    aux[0][::11] = 0
    for p, (g, out) in gs.items():
        g.replay()
        check(out, base, p)
    for t, s in zip((data[0], aux[1], aux[0]), saved, strict=True):
        t.copy_(s)
    samples = {p: [] for p in gs}
    for iteration in range(10):
        for p in list(gs)[:: 1 - 2 * (iteration % 2)]:
            g, _ = gs[p]
            g.replay()
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(12):
                g.replay()
            b.record()
            b.synchronize()
            if iteration >= 2:
                samples[p].append(a.elapsed_time(b) * 1000 / 12)
    for p, times in samples.items():
        print(
            routed,
            p,
            round(median(times), 3),
            round(median(samples[None]) / median(times), 4),
            flush=True,
        )
    return [{"plan": p, "us": t} for p, t in samples.items()]


def check(out, base, plan):
    for i, (a, b) in enumerate(zip(out, base, strict=True)):
        if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            raise ValueError((plan, i, a.shape, (a != b).sum().item()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokens", type=int, choices=(32768, 65536))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        record = {
            "tokens": args.tokens,
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "routed": compare(args.tokens, True),
            "shared": compare(args.tokens, False),
        }
        with args.out.open("x") as f:
            json.dump(record, f, allow_nan=False)
