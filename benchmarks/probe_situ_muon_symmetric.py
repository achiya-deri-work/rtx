"""Check FP32 master, model and momentum parity and screen complete dense steps."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch

from . import probe_situ_dense_muon as base
from .situ_muon_symmetric import grouped


@torch.no_grad()
def screen():
    entries = base.fixture(
        768, 4, [(2304, 768, 64), (768, 768, 768), (1024, 768, 512), (768, 512, 768)]
    )
    plan = base.groups(entries, 768)
    clip = torch.ones((), device="cuda")
    rates = clip.new_tensor([1 - 3e-5, -3e-4 * 0.2 * math.sqrt(768)])
    state = [t for row in entries for t in row[:3]]
    initial = [t.clone() for t in state]
    graphs = {}
    errors = {}
    for key in ("base", "sym", "join"):

        def run(k=key):
            if k == "base":
                base.grouped(plan, clip, rates)
            else:
                grouped(plan, clip, rates, join=k == "join")

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            run()
        torch._foreach_copy_(state, initial)
        gen = torch.Generator(device="cuda").manual_seed(271)
        for i in range(32):
            clip.fill_((0.01, 1, 0.127, 0.909)[i % 4])
            for p, *_ in entries:
                p.grad.normal_(0, (1e-6, 0.001, 0.1, 1e-3)[i % 4], generator=gen)
            graph.replay()
        if key == "base":
            ref = [t.clone() for t in state]
        errors[key] = [
            (j, int((a != b).sum().item()), (a - b).abs().max().item())
            for j, (a, b) in enumerate(zip(state, ref, strict=True))
            if not torch.equal(a, b)
        ]
        graphs[key] = graph
        print(key, errors[key][:6], flush=True)
    samples = {k: [] for k in graphs}
    for i in range(18):
        for k in list(graphs)[:: -1 if i % 2 else 1]:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(20):
                graphs[k].replay()
            b.record()
            b.synchronize()
            if i >= 2:
                samples[k].append(a.elapsed_time(b) / 20)
    print({k: median(v) for k, v in samples.items()}, flush=True)
    return {
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "errors": errors,
        "ms": samples,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        doc = screen()
    with args.out.open("x") as f:
        json.dump(doc, f, allow_nan=False)
