"""Matched whole-sublayer probes for the packed MXFP8 attention tuner.

Run one group per idle SM120 GPU. Timings include Q/K/V projections and
backward. The same two captured graphs see every offset vector for a shape.
"""
import argparse
import hashlib
from itertools import accumulate
import json
import os
from pathlib import Path
import time

import torch
import triton

import rtx
from rtx.autotune.mxfp8_attention import compare
from rtx.autotune.self_attention import _revision
from rtx.self_attention import _run

PACKS = {
    "flat": (1024,) * 16,
    "images": (256, 256, 400, 784, 1024, 1600, 1936, 1936) * 2,
    "skew": (2048, 1792, 255, 1) * 4,
    "slots": (2048, 0) * 8,
}
GROUPS = {
    "encoder": [(8, 64, False), (8, 128, False)],
    "decoder": [(2, 64, True), (2, 128, True)],
}


def probe(hk, d, causal):
    torch.manual_seed(419)
    width = 8*d
    layer = rtx.MXFP8SelfAttention(width, num_kv_heads=hk, causal=causal, device="cuda")
    x = torch.randn(16384, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angle = torch.randn(len(x), d//2, device="cuda")
    sin, cos = angle.sin(), angle.cos()
    cu = torch.empty(17, device="cuda", dtype=torch.int32)
    dy = torch.randn_like(x)
    leaves = (x, *layer.parameters())

    def load(name):
        lengths = PACKS[name]
        assert sum(lengths) == len(x)
        cu.copy_(torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32))

    def capture(schedule, bound):
        args = layer._arguments(x, sin, cos, cu, bound)
        def step():
            y = _run(*args, schedule)
            return y.detach(), *torch.autograd.grad(y, leaves, dy)

        step()
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = step()
        return graph, outputs

    def trial(name, first, second, a, b):
        lengths = PACKS[name]
        assert max(lengths) <= min(a[1], b[1])
        load(name)
        for _ in range(3):
            first[0].replay()
            second[0].replay()
        error = torch.stack([(u.float() - v.float()).norm() / u.float().norm().clamp_min(1e-10)
                             for u, v in zip(first[1], second[1], strict=True)]).tolist()
        if not all(0 <= e <= .005 for e in error):
            raise RuntimeError((name, a, b, error))
        # Reproduce the short on-device decision independently of the spaced check.
        quick = compare(first[0], second[0], repeats=2, gap=0)
        result = compare(first[0], second[0], repeats=4, gap=4)
        return dict(kv_heads=hk, head_dim=d, causal=causal, name=name, lengths=lengths,
                    A=a, B=b, relative_l2=error, quick=quick, spaced=result)

    load("flat")
    ref = capture(8, 2048)
    alt = capture(6, 2048)
    for name in PACKS:
        yield trial(name, ref, alt, (8, 2048), (6, 2048))
    del alt
    load("flat")
    yield trial("flat", ref, capture(8, 1024), (8, 2048), (8, 1024))
    load("images")
    yield trial("images", capture(8, 4096), ref, (8, 4096), (8, 2048))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    meta = dict(group=args.group, torch=str(torch.__version__), triton=triton.__version__,
                gpu=torch.cuda.get_device_name(), ordinal=os.environ.get("CUDA_VISIBLE_DEVICES"),
                source=_revision(), script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                repeats=4, seed=419, start=time.time())
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in GROUPS[args.group]:
            for row in probe(*shape):
                print(json.dumps(dict(meta=meta, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
