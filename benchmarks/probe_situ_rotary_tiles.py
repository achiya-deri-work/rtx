"""Screen inverse RoPE and QK/V packing including both MS-EDEN axes."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.models.decoder import RotaryEmbedding

from .compare_situ_published_model import settings
from .d512_rotary import transform


def probe(m, d, sweep):
    torch.manual_seed(713)
    b = m // 512

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    norm = rand(2, 64)
    c, s = RotaryEmbedding(64, 512, theta=1e4, device="cuda").values(512)
    proj = rand(b, 512, 3 * d)
    grads = [rand(b, 512, d // 64, 64) for _ in range(3)]
    graphs, outputs = [], []
    if sweep:
        options = [
            (False, 1, 1),
            (True, 1, 1),
            (True, 2, 1),
            (True, 4, 1),
            (True, 1, 4),
            (True, 1, 16),
        ]
        plans = [(t, False, v, u, s0) for v, u, s0 in options for t in (1, 2, 4)]
    else:
        plans = [(t, z, False, 1, 1) for z in (False, True) for t in (1, 2, 4)]
    for t, z, v, u, stripe in plans:

        def run(t=t, z=z, v=v, u=u, stripe=stripe):
            return transform(
                proj,
                norm,
                c,
                s,
                *grads,
                rows=8,
                tiles=t,
                zero_safe=z,
                vector=v,
                unroll=u,
                stripe=stripe,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs.append(run())
        graphs.append(graph)
        print("captured", t, z)
    result = []
    for sparse in (False, True):
        if sparse:
            proj[::2].zero_()
            norm[0, ::3].zero_()
            for g in grads:
                g[:, ::4].zero_()
        for i, graph in enumerate(graphs):
            graph.replay()
            for j, (a, b0) in enumerate(zip(outputs[0], outputs[i], strict=True)):
                assert torch.equal(a.view(torch.uint8), b0.view(torch.uint8)), (
                    i,
                    j,
                    sparse,
                )
        samples = [[] for _ in graphs]
        for k in range(14):
            order = range(len(graphs))
            for i in order if k % 2 == 0 else reversed(order):
                a, b1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(24):
                    graphs[i].replay()
                b1.record()
                b1.synchronize()
                if k >= 2:
                    samples[i].append(a.elapsed_time(b1) * 1000 / 24)
        print(sparse, [round(median(row), 2) for row in samples])
        result.append(samples)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "tokens": m,
        "width": d,
        "plans": plans,
        "us": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(32768, 65536), required=True)
    p.add_argument("--width", type=int, choices=(768, 1024), default=768)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        rec = probe(args.tokens, args.width, args.sweep)
    with args.out.open("x") as f:
        json.dump(rec, f, allow_nan=False)
