"""Measure exact gate epilogues on a fixed routed SiTU pool."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_eden import _product

from .compare_situ_mx import cases
from .situ_gate_overlay import gate_schedule


def configs(suite):
    yield (16, 3, 4, False)
    if suite in ("logical", "register"):
        for stages in (3, 2, 4):
            for unroll in (4, 1):
                yield (16, stages, unroll, suite)
        return
    if suite == "stripe":
        for s in (2, 3):
            for u in (1, 4):
                yield (16, s, u, "stripe")
        for s in (3, 4):
            for u in (1, 4):
                yield (16, s, u, True)
        return
    for w in (8, 16):
        for u in (1, 4):
            for alias in (True, False):
                yield (w, 2, u, alias)


def trial(idx, save, suite, *, variants=None, context=gate_schedule):
    schedules = list(configs(suite)) if variants is None else variants
    e, c, k, d, h = cases("moe")[idx][0]
    m = e * c
    torch.manual_seed(241)

    def packed(n):
        return torch.randint(256, (n, d // 2), device="cuda", dtype=torch.uint8)

    def scale(n):
        return torch.rand(n, d // 16, device="cuda").to(torch.float8_e4m3fn)

    inputs = [
        packed(m),
        packed(e * 2 * h),
        scale(m),
        scale(e * 2 * h),
        torch.tensor([0.5, 0.01], device="cuda"),
        [torch.rand(m, device="cuda")],
    ]
    if suite == "register":
        n = e * 2 * h
        order = torch.arange(n, device="cuda")
        order = (order & ~48) | ((order & 16) << 1) | ((order & 32) >> 1)
        swapped = inputs.copy()
        swapped[1] = inputs[1][order]
        logical = (
            inputs[3]
            .view(torch.uint8)
            .view(n // 128, d // 128, 2, 32, 4, 4)
            .permute(0, 4, 3, 1, 2, 5)
            .reshape(n, d // 16)
        )
        swapped[3] = (
            logical[order]
            .view(n // 128, 4, 32, d // 128, 2, 4)
            .permute(0, 3, 4, 2, 1, 5)
            .contiguous()
            .view(n, d // 16)
            .view(torch.float8_e4m3fn)
        )

    def run():
        selected = swapped if cfg[-1] == "register" else inputs
        return _product(*selected, "gate_tma_row", 16, experts=e, save_pre=save)

    graphs = []
    for cfg in schedules:
        with context(*cfg):
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = run()
        graphs.append((graph, out))
    for seed in (511, 521, 531):
        torch.manual_seed(seed)
        for x in inputs[:2]:
            x.random_(0, 256)
        inputs[-1][0].uniform_()
        if suite == "register":
            swapped[1].copy_(inputs[1][order])
        for cfg, (graph, out) in zip(schedules, graphs, strict=True):
            for t in out:
                t.view(torch.uint8).fill_(165)
            graph.replay()
            for j, (x, y) in enumerate(zip(out, graphs[0][1], strict=True)):
                if not save and j == 0:
                    continue
                if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                    raise ValueError(
                        (
                            idx,
                            cfg,
                            j,
                            (x.view(torch.uint8) != y.view(torch.uint8)).sum().item(),
                        )
                    )
    rng = random.Random(412)
    samples = [[] for _ in graphs]
    events = []
    for it in range(14):
        for j in rng.sample(range(len(graphs)), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(16):
                graphs[j][0].replay()
            b.record()
            if it >= 2:
                events.append((a, b, j))
    torch.cuda.synchronize()
    for a, b, j in events:
        samples[j].append(a.elapsed_time(b) * 1000 / 16)
    print(idx, save, [round(median(s), 2) for s in samples], flush=True)
    return {
        "index": idx,
        "shape": [e, c, k, d, h],
        "save": save,
        "configs": schedules,
        "samples_us": samples,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--inference", action="store_true")
    p.add_argument(
        "--suite", choices=("alias", "stripe", "register", "logical"), default="alias"
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            rows.append(trial(i, not a.inference, a.suite))
            a.out.write_text(json.dumps(rows, indent=1) + "\n")
