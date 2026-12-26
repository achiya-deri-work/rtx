"""Time one or eight independent projections per graph with fixed schedules.

Each layer owns distinct BF16 inputs, weights, incoming gradients, outputs
and gradient buffers. Calls are serial in graph order. No batching or sharing
of packed weights. Depth is a diagnostic for replay costs, not model depth.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_projection_handoff as job
from .compare_situ_mx import measure, speed


def capture(key, inputs, depth):
    wave = job.wave
    if key == "mx":
        fn, _ = wave.plan("mx", 1, wave.MXFP8Problem(4096, 512, 512))
    else:
        fn = partial(wave.wave, stages=4, dw="64x64")
    wait = key == "early"

    def pack(*args):
        return job.Trigger(*args, 8, "early" if wait else "serial")

    def compile_wave(p, k, stages, epi, slots):
        return job.gemm(stages, wait)

    torch.compiler.reset()
    with (
        patch.object(wave, "compile_wave", compile_wave),
        patch.object(wave, "FastPack", pack),
    ):
        return capture_set(fn, inputs, depth)


def capture_set(fn, inputs, depth):
    op = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    x, w, y = inputs[0]
    for _ in range(3):
        torch.autograd.grad(op(x, w), (x, w), y)
    graphs = []
    for n in depth:
        f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        subset = inputs[:n]
        with torch.cuda.graph(f, stream=torch.cuda.current_stream()):
            outputs = tuple(op(x, w) for x, w, _ in subset)
        with torch.cuda.graph(b, stream=torch.cuda.current_stream()):
            grads = tuple(
                torch.autograd.grad(o, (x, w), y)
                for o, (x, w, y) in reversed(tuple(zip(outputs, subset, strict=True)))
            )
        graphs.append((f, b, outputs, grads))
    return dict(zip(depth, graphs, strict=True))


@torch.no_grad()
def check(arms, inputs, n, seed):
    torch.manual_seed(seed)
    for x, w, y in inputs[:n]:
        x.normal_()
        w.normal_(std=0.02)
        y.normal_(std=0.01)
    state = torch.cuda.get_rng_state()
    for key in ("serial", "early", "mx"):
        torch.cuda.set_rng_state(state)
        f, b, out, grad = arms[key][n]
        f.replay()
        b.replay()
        if key == "serial":
            expect = torch.cuda.get_rng_state()
            if torch.equal(expect, state):
                raise ValueError("Missing random draws")
        elif key == "early" and not torch.equal(expect, torch.cuda.get_rng_state()):
            raise ValueError("Different random draws")
        for i, (x, w, y) in enumerate(inputs[:n]):
            dx, dw = grad[-1 - i]
            if key == "early":
                _, _, ref, g = arms["serial"][n]
                for a, bv in zip((out[i], dx, dw), (ref[i], *g[-1 - i]), strict=True):
                    if not torch.equal(a.view(torch.uint8), bv.view(torch.uint8)):
                        raise ValueError((key, n, i))
            if not all(t.isfinite().all().item() for t in (out[i], dx, dw)):
                raise ValueError("Nonfinite result")


def run(reverse, *, compare_control=False):
    torch.manual_seed(811)

    def draw(rows, scale, grad=True):
        return (
            torch.randn(rows, 512, device="cuda")
            .mul_(scale)
            .bfloat16()
            .requires_grad_(grad)
        )

    inputs = [
        (draw(4096, 1.0), draw(512, 0.02), draw(4096, 0.01, False)) for _ in range(8)
    ]
    step = -1 if reverse else 1
    depths = (1, 8)[::step]
    arms = {k: capture(k, inputs, depths) for k in ("mx", "serial", "early")[::step]}
    results = {}
    for n in depths:
        for seed in (811, 812, 813):
            check(arms, inputs, n, seed)
        results[n] = {}
        for base in ("mx", "serial")[::step]:
            pair = measure(
                {"mx": arms[base][n], "nv": arms["early"][n]}, ("mx", "nv")[::step], 12
            )
            ratios, sp = speed(pair["groups"])
            results[n][base] = {**pair, "speedup": sp, "ratios": ratios}
            print(n, base, sp, flush=True)
        if compare_control:
            pair = measure(
                {"mx": arms["mx"][n], "nv": arms["serial"][n]}, ("mx", "nv")[::step], 12
            )
            ratios, sp = speed(pair["groups"])
            results[n]["mx_control"] = {**pair, "speedup": sp, "ratios": ratios}
            print(n, "mx_control", sp, flush=True)
        check(arms, inputs, n, 814)
    return {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(json.dumps(run(a.reverse), allow_nan=False) + "\n")
