"""Compare dense projection updates, retaining every FP32 state tensor."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch

from .compare_situ_published_model import settings
from .situ_dense_muon import grouped, groups, rate_table, reference


def fixture(d, depth, shape):
    torch.manual_seed(711)
    entries = []
    for _ in range(depth):
        for h, w, rows in shape:
            m = torch.randn(h, w, device="cuda") * 0.01
            p = m.bfloat16()
            p.grad = torch.randn_like(p) * 0.002
            entries.append((p, m, torch.randn_like(m) * 0.001, rows))
    return entries


@torch.no_grad()
def compare(d, depth, shape, *, expanded=False):
    entries = fixture(d, depth, shape)
    plan = groups(entries, d, expanded=expanded)
    clip = torch.tensor(0.891, device="cuda")
    rates = clip.new_tensor([1 - 3e-5, -3e-4 * 0.2 * math.sqrt(d)])
    if expanded:
        rates = rate_table(plan)
    state = [t for row in entries for t in row[:3]]
    initial = [t.clone() for t in state]

    def reset():
        torch._foreach_copy_(state, initial)

    graphs = {}
    errors = {}
    for k in ("reference", "batched", "fused"):

        def run(key=k):
            if key == "reference":
                reference(entries, clip)
            else:
                grouped(plan, clip, rates, fused=key == "fused")

        run()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            run()
        reset()
        for c in (1.0, 0.0444, 0.891):
            clip.fill_(c)
            g.replay()
        if k == "reference":
            expected = [t.clone() for t in state]
        else:
            errors[k] = [
                (i, (a != b).sum().item(), (a - b).abs().max().item())
                for i, (a, b) in enumerate(zip(state, expected, strict=True))
                if not torch.equal(a, b)
            ]
        graphs[k] = g
    samples = {k: [] for k in graphs}
    for i in range(10):
        for k in list(graphs)[:: 1 if i % 2 else -1]:
            reset()
            g = graphs[k]
            g.replay()
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(12):
                g.replay()
            b.record()
            b.synchronize()
            if i >= 2:
                samples[k].append(a.elapsed_time(b) / 12)
    print(
        shape,
        {k: round(median(v), 5) for k, v in samples.items()},
        {k: v[:3] for k, v in errors.items()},
        flush=True,
    )
    return {"shape": shape, "ms": samples, "differences": errors}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--expanded", action="store_true")
    args = p.parse_args()
    settings()
    d = args.width
    shapes = [(3 * d, d, 64), (d, d, d), (1024, d, 512), (d, 512, d)]
    depth = 4
    if args.expanded:
        depth = {512: 6, 1024: 8}[d]
        hidden = d * 5 // 2
        shapes[2:] = [(2 * hidden, d, hidden), (d, hidden, d)]
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = {
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "depth": depth,
            "rows": [
                compare(d, depth, s, expanded=args.expanded)
                for s in [*[[v] for v in shapes], shapes]
            ],
        }
    with args.out.open("x") as file:
        json.dump(doc, file)
