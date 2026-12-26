"""Check the fused short gate against prepacked input and frozen MXFP8."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx._frozen_situ import ForwardPlan, FrozenMX, FrozenNV

from .compare_situ_stripes import inputs, mx_experts, screen
from .situ_inline_gate import run

SHAPES = [
    (32, 16, 4, 512, 128),
    (32, 32, 4, 512, 128),
    (32, 48, 4, 512, 128),
    (36, 16, 6, 768, 128),
    (64, 32, 8, 1024, 128),
    (128, 16, 4, 768, 128),
    (32, 4, 4, 512, 128),
]


@torch.inference_mode()
def probe(idx, reverse):
    shape = SHAPES[idx]
    (x, g, w, v), ids, inv, _ = inputs(shape)
    bank = FrozenNV(g, w)
    args = x, ids, v, inv

    def capture(fn):
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = fn()
        return graph, y

    graphs = {
        gate: capture(lambda gate=gate: bank(*args, ForwardPlan(gate)))
        for gate in ("short_direct", "short_wide")
    }
    for n in (4, 8, 16):
        for whole in [False, True] if n >= 8 else [False]:
            for u in (2, 4):
                tag = "whole" if whole else "inline"
                graphs[f"{tag}_{n}_{u}"] = capture(
                    lambda n=n, u=u, whole=whole: run(bank, *args, n, u, whole=whole)
                )
    for scale in (1.0, 0.0, 0.01, 4.0):
        x.normal_(std=scale)
        v.uniform_()
        expected = bank(*args)
        for key, (graph, y) in graphs.items():
            graph.replay()
            torch.testing.assert_close(
                y, expected, rtol=0, atol=0, msg=lambda m, key=key: key + " " + m
            )
    mx = [FrozenMX(g, w, mx_experts(i, shape[1])) for i in range(2)]
    for i, b in enumerate(mx):
        graphs[f"mx{i}"] = capture(lambda b=b: b(*args))
    if reverse:
        graphs = dict(reversed(graphs.items()))
    for _ in range(60):
        for g, _ in graphs.values():
            g.replay()
    times = screen(graphs)
    print(shape, {k: round(median(vv), 3) for k, vv in times.items()}, flush=True)
    return {"shape": shape, "us": times}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", type=int, default=list(range(len(SHAPES))))
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = {
            "torch": str(torch.__version__),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "rows": [],
        }
        for i in a.ids:
            report["rows"].append(probe(i, a.reverse))
            a.out.write_text(json.dumps(report, indent=2, allow_nan=False))
