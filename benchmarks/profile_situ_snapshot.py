"""Measure construction of a frozen H128 bank. A creates both orientations."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx._frozen_situ import FrozenNV, _validate_weights
from rtx.experimental_situ_eden import _peaks
from rtx.experimental_situ_moe import _square_weights

from .compare_situ_inference import ORDERS, measure


class Previous(torch.nn.Module):
    """Pre-change H128 constructor, including lifetimes of discarded layouts."""

    @torch.no_grad()
    def __init__(self, gu, w):
        super().__init__()
        _validate_weights(gu, w)
        e, d, h = w.shape
        self.e, self.d, self.h = e, d, h
        self.square_weights = True
        self.panel = 0
        gu, w = gu.flatten(0, 1), w.flatten(0, 1)
        dummy = gu.new_zeros((128, d))
        _, _ones, f = _peaks(dummy, gu, w, 0.5, False, e)
        self.register_buffer("outer", torch.stack((f[1], f[3])))
        g, sg, *_ = _square_weights(gu, f[1:2], e, True, True, 0)
        b, sb, *_ = _square_weights(w, f[3:], e, False, False, 0)
        for name, t in (("g", g), ("sg", sg), ("b", b), ("sb", sb)):
            self.register_buffer(name, t)
        self.eval()


@torch.inference_mode()
def compare(e, d):
    torch.manual_seed(711)
    gu = torch.empty(e, 256, d, device="cuda", dtype=torch.bfloat16).normal_(std=0.02)
    w = torch.empty(e, d, 128, device="cuda", dtype=torch.bfloat16).normal_(std=0.02)
    arms = {"A": Previous, "B": FrozenNV}
    for cls in arms.values():
        for _ in range(4):
            cls(gu, w)
    torch.cuda.synchronize()
    allocations = {}
    modules = {}
    graphs = {}
    wall = {k: [] for k in arms}
    for key, cls in arms.items():
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        obj = cls(gu, w)
        torch.cuda.synchronize()
        allocations[key] = {
            "peak": torch.cuda.max_memory_allocated() - baseline,
            "retained": torch.cuda.memory_allocated() - baseline,
        }
        del obj
        assert torch.cuda.memory_allocated() == baseline
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            modules[key] = cls(gu, w)
        graphs[key] = graph
    for std in (0.02, 0.1, 0.0, 1e-5):
        for src in (gu, w):
            src.normal_(std=std)
        for graph in graphs.values():
            graph.replay()
        expected = Previous(gu, w).state_dict()
        for obj in modules.values():
            for name, t in obj.state_dict().items():
                assert torch.equal(
                    t.view(torch.uint8), expected[name].view(torch.uint8)
                )
    for src in (gu, w):
        src.normal_(std=0.02)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    for key in "".join(ORDERS):
        t = time.perf_counter()
        obj = arms[key](gu, w)
        torch.cuda.synchronize()
        wall[key].append(1000 * (time.perf_counter() - t))
        del obj
    assert torch.cuda.memory_allocated() == baseline
    data = measure(graphs, 16)
    print(
        e,
        d,
        allocations,
        {k: median(v) for k, v in wall.items()},
        data["speedup"],
        flush=True,
    )
    return {
        "experts": e,
        "width": d,
        "allocations_bytes": allocations,
        "setup_wall_ms": wall,
        **data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for e, d in ((128, 768), (36, 768), (64, 1024), (32, 512)):
            rows.append(compare(e, d))
            args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
