"""SM120 fixed 4/6 projection pack -> TMA, with and without dependent launch.

The packed operands retain PairPack's native layouts. One warp writes 256
elements, with a pair of lanes per 16-element scale. The trigger only allows
the next grid to start setup. All its threads wait before the CTA barrier
preceding the first TMA copy. There is no dependence back to the producer.
"""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import median
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.fp4 import _packed_fp4_view
from rtx.kernels.mxfp8_saved import launch

from . import probe_projection_cooperative as coop
from .probe_eden_pack import FastPack
from .probe_projection_wave import P


@dataclass(frozen=True)
class Trigger(FastPack):
    warps: int
    when: str

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args, m).launch(
            grid=((m + n) * (self.width // 256) // self.warps, 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        w, f, qx, sx, qw, sw = args
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        split = m * self.width // 256
        if cutlass.const_expr(self.when == "early"):
            nvvm.griddepcontrol("launch_dependents")
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (warp == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        if warp < split:
            self.pack(x, qx, sx, warp, fx)
        else:
            self.pack(w, qw, sw, warp - split, fw)
        if cutlass.const_expr(self.when == "late"):
            nvvm.griddepcontrol("launch_dependents")


class Wait(coop.Cooperative):
    wait_for_pack = True


@lru_cache(maxsize=8)
def gemm(stages, wait):
    cls = Wait if wait else coop.Cooperative
    if wait and not hasattr(coop.Cooperative, "wait_for_pack"):
        raise RuntimeError("Missing consumer wait")
    with patch.object(coop, "Cooperative", cls):
        return coop.compile_cooperative.__wrapped__(P, 128, stages, (64, 64), 2)


def build(x, w, op, fn, copies=1):
    m, n = P.m, P.n
    out = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
    qx, sx, qw, sw, f = out
    y = x.new_empty(m, n)

    def forward():
        launch(op, m, n, x, w, f, qx, sx, qw, sw)
        fn(
            _packed_fp4_view(qx),
            _packed_fp4_view(qw),
            sx.view(m // 128, 4, 1024),
            sw.view(n // 128, 4, 1024),
            y,
            f,
        )

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(copies):
            forward()
    return graph, (*out, y)


def run(reverse, copies, trace):
    torch.manual_seed(744)
    x = torch.randn(P.m, P.k, device="cuda").bfloat16()
    w = torch.randn(P.n, P.k, device="cuda").mul_(0.02).bfloat16()
    arms = {"base": build(x, w, FastPack(P.k, True, "rcp"), gemm(4, False), copies)}
    for when in ("serial", "early", "late"):
        for warps in (2, 4, 8, 16):
            arms[f"{when}_{warps}"] = build(
                x,
                w,
                Trigger(P.k, True, "rcp", warps, when),
                gemm(4, when != "serial"),
                copies,
            )
    for i in range(8):
        x.normal_(std=1.0 if i else 0.0)
        w.normal_(std=0.02)
        for key, (graph, out) in arms.items():
            for t in out:
                t.view(torch.uint8).fill_(43 if key == "base" else 125)
            graph.replay()
            for j, (a, b) in enumerate(zip(arms["base"][1], out, strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise AssertionError((key, i, j))
    print("checked", flush=True)
    if trace:
        for key in ("base", "early_4", "late_4"):
            for _ in range(32):
                arms[key][0].replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for key in ("base", "early_4", "late_4"):
            with torch.cuda.nvtx.range(key):
                for _ in range(32):
                    arms[key][0].replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return {"order": ["base", "early_4", "late_4"], "replays": 32, "copies": copies}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rng = Random(884 + reverse)
    times = {key: [] for key in arms}
    for i in range(32):
        for key in rng.sample(list(arms), len(arms)):
            f = arms[key][0]
            f.replay()
            events[0].record()
            for _ in range(64 // copies):
                f.replay()
            events[1].record()
            events[1].synchronize()
            if i >= 8:
                times[key].append(events[0].elapsed_time(events[1]) * 1000 / 64)
    print({k: round(median(t), 3) for k, t in times.items()}, flush=True)
    return {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "us": times,
        "replays": 64 // copies,
        "copies": copies,
        "checks": 8,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--copies", type=int, choices=[1, 16], default=1)
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(
            json.dumps(run(a.reverse, a.copies, a.trace), allow_nan=False) + "\n"
        )
