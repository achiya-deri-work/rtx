"""Screen exact H128 Muon schedules before interleaved complete-model timing."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import torch

from rtx.kernels.expert_muon import FullMomentum, FullPublish
from rtx.kernels.mxfp8_saved import launch

from .compare_situ_published_model import settings, summaries
from .g2detr_grouped_muon import _batched_zeropower
from .situ_h128_muon import Schedule, solve


def plans():
    s = Schedule()
    return {
        "torch": None,
        "base": s,
        "separate": replace(s, publish=0),
        "partial": replace(s, publish=2),
        "narrow": replace(s, columns=1),
        "deep": replace(s, apply_stages=4),
        "poly3": replace(s, poly_stages=3),
        "g2": replace(s, gram_stages=2),
        "g4": replace(s, gram_stages=4),
        "g32": replace(s, gram_k=32),
        "g32x2": replace(s, gram_k=32, gram_warps=2),
        "g32s4": replace(s, gram_k=32, gram_stages=4),
    }


def fixture(width, down, collect=True):
    e = {512: 32, 768: 128, 1024: 64}[width]
    shape = (e, width, 128) if down else (e, 256, width)
    torch.manual_seed(764)
    g = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    initial = torch.randn_like(g, dtype=torch.float32) * 0.02
    m = initial.clone()
    model = initial.bfloat16()
    buf = torch.zeros_like(initial)
    peak = summaries([model])[0] if collect else None
    rates = m.new_tensor([1 - 0.1 * 3e-4, -3e-4 * 0.2 * math.sqrt(width)])
    clip = m.new_tensor(0.67)

    def reset():
        m.copy_(initial)
        buf.zero_()

    def step(s):
        look = torch.empty_like(g)
        launch(FullMomentum(), g.numel(), 1, buf, g, clip, look)
        x = look if down else look.view(-1, 128, width)
        if s is None:
            delta = _batched_zeropower(x, (3.4445, -4.775, 2.0315), 5, 1e-7)
            launch(
                FullPublish(collect),
                g.numel(),
                1,
                m,
                delta.contiguous(),
                model,
                peak if collect else model.new_empty(0),
                rates,
            )
        else:
            solve(x, m, model, peak, rates, schedule=s)

    return step, reset, [m, model, buf] + ([peak] if collect else []), g, clip


def capture(step, s):
    step(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        step(s)
    return g


def screen(width, down):
    step, reset, state, _grad, _clip = fixture(width, down)
    options = plans()
    graphs = {}
    for key, s in options.items():
        graphs[key] = capture(step, s)
        reset()
        for _ in range(3):
            graphs[key].replay()
        if key == "torch":
            ref = [t.clone() for t in state]
        else:
            for i, (a, b) in enumerate(zip(ref, state, strict=True)):
                if not torch.equal(a, b):
                    raise AssertionError(
                        (
                            key,
                            i,
                            (a != b).sum().item(),
                            (a.float() - b.float()).abs().max().item(),
                        )
                    )
    samples = {k: [] for k in graphs}
    for i in range(10):
        for k in list(graphs)[:: -1 if i % 2 else 1]:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(12):
                graphs[k].replay()
            b.record()
            b.synchronize()
            if i >= 2:
                samples[k].append(a.elapsed_time(b) / 12)
    times = {k: round(median(v), 5) for k, v in samples.items()}
    print(width, down, times, flush=True)
    return {
        "ms": samples,
        "schedules": {k: asdict(s) if s else None for k, s in options.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("width", type=int, choices=(768, 1024))
    args = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = {k: screen(args.width, k == "down") for k in ("gate_up", "down")}
    with args.out.open("x") as f:
        json.dump(results, f)
