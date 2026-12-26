"""Measure one dynamic D512 O forward and backward within one CUDA graph.

Compare phase markers in the graph to the two-graph protocol. Check
uninstrumented F+B separately to bound any impact of the markers.
"""

import argparse
import json
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.fp4 import _packed_fp4_view

from . import check_projection_bf16 as fixed

supply = fixed.supply


def capture(key, args):
    x, w, dy = args
    fn = fixed.study.product(fixed.WIN[:7])
    pack = fixed.study.native.pack(12, "error")
    launches = []

    def dispatch(p, cfg, a, b, qx, sx, qw, sw, f):
        assert (p.m, p.n, p.k) == (4096, 512, 512)
        if torch.cuda.is_current_stream_capturing():
            launches.append((a.data_ptr(), b.data_ptr()))
        out = torch.empty_like(a)
        supply.pipe.launch(pack, p.m, p.n, a, b, f, qx, sx, qw, sw)
        fn(
            _packed_fp4_view(qx),
            _packed_fp4_view(qw),
            sx.view(-1, 4, 1024),
            sw.view(-1, 4, 1024),
            out,
            f,
        )
        return out

    if key == "mx":
        func, _ = supply.plan("mx", 1, supply.MXFP8Problem(4096, 512, 512))
    else:
        func = partial(
            supply.direct_projection,
            fwd=supply.Pipeline(stages=2, unroll=3, stripe=2).key,
            dx="coop_3",
            dw="64x64",
            parallel="dw_first",
            prepack=False,
        )
    torch.compiler.reset()
    graphs = {}
    with patch.object(supply.pipe, "run", dispatch) if key == "nv" else nullcontext():
        op = torch.compile(
            func, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        for _ in range(3):
            torch.autograd.grad(op(x, w), (x, w), dy)
        for mode in ("split", "inside", "joint"):
            f = torch.cuda.CUDAGraph()
            b = torch.cuda.CUDAGraph() if mode == "split" else None
            markers = []
            if mode == "inside":
                markers = [
                    torch.cuda.Event(enable_timing=True, external=True)
                    for _ in range(3)
                ]
                for event in markers:
                    event.record()
                markers[-1].synchronize()
            with torch.cuda.graph(f, stream=torch.cuda.current_stream()):
                if markers:
                    markers[0].record()
                out = op(x, w)
                if markers:
                    markers[1].record()
                if b is None:
                    grads = torch.autograd.grad(out, (x, w), dy)
                if markers:
                    markers[2].record()
            if b is not None:
                with torch.cuda.graph(b, stream=torch.cuda.current_stream()):
                    grads = torch.autograd.grad(out, (x, w), dy)
            graphs[mode] = (f, b, markers, (out, *grads))
    if key == "nv":
        assert launches == [(x.data_ptr(), w.data_ptr())] * 3
    return graphs


@torch.no_grad()
def check(arms, args, seed):
    torch.manual_seed(seed)
    for t, std in zip(args, (1, 0.02, 0.01), strict=True):
        t.normal_(std=std)
    for graphs in arms.values():
        initial = torch.cuda.get_rng_state()
        for mode, (f, b, _, outputs) in graphs.items():
            torch.cuda.set_rng_state(initial)
            f.replay()
            if b is not None:
                b.replay()
            if mode == "split":
                ref = outputs
                state = torch.cuda.get_rng_state()
                assert all(t.isfinite().all() for t in ref)
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                assert all(
                    torch.equal(a.view(torch.uint8), b0.view(torch.uint8))
                    for a, b0 in zip(outputs, ref, strict=True)
                )


def run(reverse):
    import paired_bench

    torch.manual_seed(929)

    def draw(n, std, grad=True):
        return (
            torch.randn(n, 512, device="cuda").mul_(std).bfloat16().requires_grad_(grad)
        )

    args = draw(4096, 1), draw(512, 0.02), draw(4096, 0.01, False)
    keys = ("mx", "nv")[:: -1 if reverse else 1]
    arms = {k: capture(k, args) for k in keys}
    for seed in (929, 930):
        check(arms, args, seed)
    meta = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "reverse": reverse,
        "config": fixed.WIN,
        "command": "python -P -m benchmarks.check_projection_boundary",
        "A": keys[0],
        "B": keys[1],
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    result = {}
    for mode in ("split", "inside", "joint")[:: -1 if reverse else 1]:
        recorded = {k: [] for k in keys}
        pool = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))

        def call(k, mode=mode, recorded=recorded, pool=pool):
            f, b, events, _ = arms[k][mode]
            if mode == "joint":
                f.replay()
                return
            # Keep the stream busy as the following measured unit is queued.
            # Read the event triplet before its next replay in both regimes.
            f.replay()
            if b is not None:
                b.replay()
                left, mid, right = pool
                left.record()
                f.replay()
                mid.record()
                b.replay()
                right.record()
            else:
                left, mid, right = events
                f.replay()
            torch.cuda.current_stream().synchronize()
            recorded[k].append([left.elapsed_time(mid), mid.elapsed_time(right)])

        rec = paired_bench.measure(
            partial(call, keys[0]),
            partial(call, keys[1]),
            metadata=meta,
            repeats=48 if mode == "joint" else 12,
            gap=4,
            warmup=4,
        )
        if mode != "joint":
            rec["phase_ms"] = {k: v[48:] for k, v in recorded.items()}
            assert all(len(v) == 192 for v in rec["phase_ms"].values())
        result[mode] = rec
        print(mode, "finished", flush=True)
    check(arms, args, 931)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    opts = parser.parse_args()
    if opts.out.exists():
        raise FileExistsError(opts.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(opts.reverse)
    with opts.out.open("x") as target:
        json.dump(result, target, allow_nan=False)
