"""Match FP32 E128 assignment graphs with and without fused early repair."""

import argparse
import json
from pathlib import Path

import torch

from rtx._routing_hard import HardRoutingPlan

from .profile_trained_eden import timed


def run(n, graphs):
    x = torch.randn(n, 128, device="cuda")
    arms = {}
    for fused, name in ((False, "original"), (True, "nv")):
        plan = HardRoutingPlan(
            x, 4, 5, 64, qb_backend="native_warp_wide", wide_repair=fused
        )
        plan(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = plan(x)
        arms[name] = (graph, y, plan, x)
    phases = {}
    for case in ("ties", "skew", "normal"):
        x.normal_()
        if case == "ties":
            x.round_()
        if case == "skew":
            x[:, :24].add_(1)
        for graph, *_ in arms.values():
            graph.replay()
        a, b = arms.values()
        for left, right in (
            (a[1], b[1]),
            (a[2].loads, b[2].loads),
            (a[2].phase, b[2].phase),
        ):
            if not torch.equal(left, right):
                raise ValueError((n, case))
        phases[case] = int(a[2].phase)
    print(n, phases, flush=True)
    graphs[n] = arms
    return phases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    graphs = {}
    torch.manual_seed(1701)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        phases = {n: run(n, graphs) for n in (32768, 65536)}
        result = timed(graphs, False)
        for a, b in (p.values() for p in graphs.values()):
            assert torch.equal(a[1], b[1])
        with args.out.open("x") as f:
            json.dump(
                {
                    "phases": phases,
                    "timings": result,
                    "device": str(torch.cuda.get_device_properties(0).uuid),
                    "torch": str(torch.__version__),
                },
                f,
                allow_nan=False,
            )
