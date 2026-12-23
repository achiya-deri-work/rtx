"""Isolate contraction-axis ordering in down dW. Diagnostic only."""

import argparse
import json
from pathlib import Path

import torch

from rtx._nvfp4_mlp_reference import quant4, situ
from rtx.experimental_ms_eden import _random_gradient
from rtx.experimental_ms_eden_mlp import forward_config
from rtx.fp4_mlp import _projection


def run(seed):
    torch.manual_seed(seed)

    def rand(*shape, std=1.0):
        return (torch.randn(*shape, device="cuda") * std).bfloat16()

    m, k, h = 2048, 768, 256
    x, gu = rand(m, k), rand(2 * h, k, std=0.02)
    rand(k, h, std=0.02)  # reproduce the down-weight draw
    dy = rand(m, k, std=0.01)
    x[::32] *= 12
    cfg = forward_config(h, four_over_six=True)
    hidden = x.new_empty(m, h)
    _projection(x, gu, cfg)(x, gu, hidden)
    ref = dy.float().T @ hidden.float()
    c = cfg.gate_up
    p = (
        quant4(x, c, c.x_scale_region_rows)
        @ quant4(gu, c, c.weight_scale_region_rows).T
    )
    approx = dy.float().T @ situ(*p.chunk(2, -1), cfg)[0].bfloat16().float()
    report = {"seed": seed, "ref_delta": float((ref - approx).norm() / ref.norm())}
    fixed = torch.randperm(m, device=x.device)
    # Keep 4 exceptional rows in every segment but randomize their locations.
    within = torch.rand(m // 128, 128, device=x.device).argsort(-1)
    within = (within + 128 * torch.arange(m // 128, device=x.device)[:, None]).flatten()
    for name, index in (
        ("ordered", None),
        ("within", within),
        ("fixed", fixed),
        ("fresh", None),
        ("shared_local", None),
        ("fresh_local", None),
    ):

        def execute(index=index, mode=name):
            if mode == "fresh":
                index = torch.randperm(m, device=x.device)
            if mode in ("fresh_local", "shared_local"):
                rows = m // 128 if mode == "fresh_local" else 1
                perm = torch.rand(rows, 128, device=x.device).argsort(-1)
                index = (
                    perm + 128 * torch.arange(m // 128, device=x.device)[:, None]
                ).flatten()
            a, b = (dy, hidden) if index is None else (dy[index], hidden[index])
            return _random_gradient(a, b, "dw", "{}")

        for _ in range(3):
            execute()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = execute()
        total = torch.zeros_like(ref)
        row = {}
        for i in range(1, 1025):
            graph.replay()
            total.add_(out)
            if i in (1, 16, 64, 256, 1024):
                row[i] = float((total / i - ref).norm() / ref.norm())
        report[name] = row
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        reports = [run(s) for s in (711, 712, 713)]
    print(reports, flush=True)
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
