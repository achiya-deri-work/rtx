"""Replay the E32 tail under identical compiled forward, seed and route inputs."""

import argparse
import json
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_compact_banks as study
from .probe_situ_early_x import screen
from .situ_dx_tail import SCHEDULE, TailSeeds, base_plan


def variants(fused):
    if fused == "batch":
        for batch in ("b21", "b41", "b81", "b22", "b42", "b82", "b44", "b84"):
            for width in (-16, 16, -8):
                yield f"fused_{batch}_{width}_170"
        return
    if fused:
        for blocks in (170, 128):
            for width in (8, 16, 4, -8, -16, -4):
                yield f"fused_base_{width}_{blocks}"
        return
    for width in (4, 8, 16, -16):
        for threads in (64, 128, 256):
            for order in ("dw", "end", "row", "weight", "mid"):
                yield f"{order}_base_{width}_{threads}"
    for tile in ("m", "n2", "wide", "large"):
        for order in ("dw", "end", "row", "weight"):
            yield f"{order}_{tile}_4_128"


def probe(idx, fused):
    shape, nv, _, _ = study.job.moe.config(idx)
    args, ids, inv, dy = study.pair.inputs(shape)
    nv = base_plan(idx, nv)
    prior, _ = study.capture(idx, "prior", nv, args, ids, inv, dy, "parallel")
    arms = {"prior": prior}

    def layer(x, g, w, v):
        return study.job.moe.dynamic("nv", nv, x, g, w, (ids, v, inv))

    torch.compiler.reset()
    torch.manual_seed(321)
    rewrite = TailSeeds(True)
    with config.patch(
        post_grad_custom_pre_pass=rewrite, fx_graph_cache=False, fallback_random=False
    ):
        fn = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        stream = torch.cuda.current_stream()
        for key in variants(fused):
            token = SCHEDULE.set(key)
            try:
                for _ in range(2):
                    torch.autograd.grad(fn(*args), args, dy)
                assert rewrite.hits == 1 and rewrite.counts["routed"] == 1
                f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(f, stream=stream):
                    y = fn(*args)
                with torch.cuda.graph(b, stream=stream):
                    grad = torch.autograd.grad(y, args, dy)
            finally:
                SCHEDULE.reset(token)
            graph = f, b, y, grad
            study.job.exact({"prior": prior, "nv": graph}, args, dy)
            print("exact", key)
            arms[key] = graph
    with torch.no_grad():
        torch.manual_seed(825)
        args[0].normal_()
        dy.normal_()
    times = screen(arms)
    study.change(shape, ids, inv, args, dy)
    for graph in list(arms.values())[1:]:
        study.job.exact({"prior": prior, "nv": graph}, args, dy)
    return {
        "board": study.job.perf.job.board(),
        "shape": shape,
        "times_us": times,
        "exact": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("idx", type=int, choices=(0, 5))
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--batch", action="store_true")
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        report = probe(a.idx, "batch" if a.batch else a.fused)
        with a.path.open("x") as f:
            json.dump(report, f, allow_nan=False)
