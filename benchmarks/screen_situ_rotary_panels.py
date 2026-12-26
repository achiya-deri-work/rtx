"""Measure QKV projection through QK norm and RoPE, including saved QKV."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from . import tail_fast_rope as rope
from .compare_situ_published_model import settings
from .screen_situ_hidden_panels import check
from .situ_rotary_panels import direct, mx_panels, mx_schedule, panels


def candidates(default, mx):
    for rows in (16384, 8192, 4096, 2048):
        yield rows, default, "backward_order"
        for tile in ("n2", "n4", "n1") if mx else ("plain", "k256_full_n", "k256"):
            for order in ("pack_once", "stream"):
                yield rows, tile, order


def compare(m, attention, mx):
    torch.manual_seed(711)
    runners = {}

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    x = rand(m, 768).bfloat16()
    w = (rand(2304, 768) * 0.02).bfloat16()
    norm = (1 + rand(2, 64) * 0.1).bfloat16()
    angle = torch.arange(512, device="cuda")[:, None] * 10000.0 ** (
        -torch.arange(32, device="cuda") / 32
    )
    args = norm, angle.cos(), angle.sin()
    if mx:
        from rtx import fp8

        default = "n2" if m == 32768 else "n4"
        cfg = mx_schedule(m, default)
    else:
        default = "plain" if m == 32768 else "k256_split"

    def run(p):
        if p and mx:
            raw, qk = mx_panels(x, w, *args, *p, runners)
        elif p:
            raw, qk = panels(x, w, *args, *p)
        else:
            out = (
                fp8.mxfp8_linear(x, w, autotune=False, dynamic_config=cfg)
                if mx
                else direct._direct_forward(x, w, default)
            )
            raw = out.view(-1, 512, 2304)
            qk = rope.forward(raw, *args)
        if not attention:
            return raw, qk
        q, k = qk.unbind(0)
        v = raw.view(-1, 512, 3, 12, 64)[:, :, 2]
        y = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return raw, qk, y.transpose(1, 2)

    graphs = {}
    for p in (None, *candidates(default, mx)):
        g = torch.cuda.CUDAGraph()
        run(p)
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            pair = run(p)
        g.replay()
        if p is None:
            base = pair
        else:
            check(pair, base, p)
        graphs[p] = (g, pair)
    saved = x.clone(), w.clone()
    x[::19] = 0
    w[::11] = 0
    for p, (g, pair) in graphs.items():
        g.replay()
        check(pair, base, p)
    x.copy_(saved[0])
    w.copy_(saved[1])
    samples = {p: [] for p in graphs}
    for j in range(12):
        for p in list(graphs)[:: 1 - 2 * (j % 2)]:
            g, _ = graphs[p]
            g.replay()
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(16):
                g.replay()
            b.record()
            b.synchronize()
            if j >= 2:
                samples[p].append(1000 * a.elapsed_time(b) / 16)
    for p, values in sorted(samples.items(), key=lambda v: median(v[1])):
        print(
            p,
            round(median(values), 2),
            round(median(samples[None]) / median(values), 4),
            flush=True,
        )
    return [{"plan": p, "us": v} for p, v in samples.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=int, choices=(32768, 65536))
    parser.add_argument("out", type=Path)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--mx", action="store_true")
    args = parser.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = {
            "tokens": args.tokens,
            "gpu": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "attention": args.attention,
            "mx": args.mx,
            "samples": compare(args.tokens, args.attention, args.mx),
        }
        with args.out.open("x") as f:
            json.dump(result, f, allow_nan=False)
