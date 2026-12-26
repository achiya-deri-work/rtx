"""Rank projection schedules with distinct tensors and real backward traffic."""

import argparse
import json
import random
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cutlass
import torch

from rtx.fp4 import _packed_fp4_view

from . import probe_projection_slots as slots
from . import probe_projection_supply as supply


def capture(inputs, op, spec):
    fn = slots.product(spec)
    calls = []

    def dispatch(p, cfg, x, w, qx, sx, qw, sw, f):
        assert (p.m, p.n, p.k) == (4096, 512, 512)
        if torch.cuda.is_current_stream_capturing():
            calls.append((x.data_ptr(), w.data_ptr()))
        out = torch.empty_like(x)
        supply.pipe.launch(
            slots.compact.pack(6, "clamp"), p.m, p.n, x, w, f, qx, sx, qw, sw
        )
        fn(
            _packed_fp4_view(qx),
            _packed_fp4_view(qw),
            sx.view(-1, 4, 1024),
            sw.view(-1, 4, 1024),
            out,
            f,
        )
        return out

    result = {}
    with patch.object(supply.pipe, "run", dispatch):
        x, w, y = inputs[0]
        torch.autograd.grad(op(x, w), (x, w), y)
        for n in (1, 8):
            subset = inputs[:n]
            f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            calls.clear()
            with torch.cuda.graph(f, stream=torch.cuda.current_stream()):
                outputs = tuple(op(x, w) for x, w, _ in subset)
            assert calls == [(x.data_ptr(), w.data_ptr()) for x, w, _ in subset]
            with torch.cuda.graph(b, stream=torch.cuda.current_stream()):
                grads = tuple(
                    t
                    for out, (x, w, y) in reversed(
                        tuple(zip(outputs, subset, strict=True))
                    )
                    for t in torch.autograd.grad(out, (x, w), y)
                )
            result[n] = f, b, (*outputs, *grads)
    return result


@torch.no_grad()
def check(inputs, arms):
    for seed in (846, 847):
        torch.manual_seed(seed)
        for x, w, y in inputs:
            x.normal_()
            w.normal_(std=0.02)
            y.normal_(std=0.01)
        for n in (1, 8):
            rng = torch.cuda.get_rng_state()
            ref = None
            for k, graphs in arms.items():
                f, b, values = graphs[n]
                torch.cuda.set_rng_state(rng)
                f.replay()
                b.replay()
                if ref is None:
                    ref = values
                    after = torch.cuda.get_rng_state()
                    assert not torch.equal(rng, after)
                    assert all(v.isfinite().all() for v in values)
                else:
                    assert torch.equal(after, torch.cuda.get_rng_state())
                    for a, z in zip(ref, values, strict=True):
                        assert torch.equal(a.view(torch.uint8), z.view(torch.uint8)), (
                            k,
                            n,
                            seed,
                        )


def run(reverse, smoke):
    torch.manual_seed(845)

    def draw(rows, s, grad=True):
        return (
            (torch.randn(rows, 512, device="cuda") * s).bfloat16().requires_grad_(grad)
        )

    inputs = [
        (draw(4096, 1), draw(512, 0.02), draw(4096, 0.01, False)) for _ in range(8)
    ]
    assert len({t.data_ptr() for ts in inputs for t in ts}) == 24
    op = torch.compile(
        partial(
            supply.direct_projection,
            fwd=supply.Pipeline(stages=2, unroll=3, stripe=2).key,
            dx="coop_3",
            dw="64x64",
            parallel="dw_first",
            prepack=False,
        ),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )
    arms = {}
    plans = list(slots.plans())
    if smoke:
        plans = plans[:4]
    if reverse:
        plans[1:] = plans[1:][::-1]
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for spec in plans:
        key = "_".join(map(str, spec))
        arms[key] = capture(inputs, op, spec)
        print("built", key, torch.cuda.memory_allocated() >> 20, flush=True)
    torch.cuda.synchronize()
    setup = perf_counter() - start
    check(inputs, arms)
    print("checked", flush=True)
    rng = random.Random(861 + int(reverse))
    cases = [
        (k, n, backward) for k in arms for n in [1, 8] for backward in [False, True]
    ]
    times = {
        f"{n}_{int(b)}": {k: [] for k in arms} for n in [1, 8] for b in [False, True]
    }
    events = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(12)
    ]
    for j in range(20):
        for k, n, backward in rng.sample(cases, len(cases)):
            f, b, _ = arms[k][n]
            f.replay()
            if backward:
                b.replay()
            for left, mid, right in events:
                left.record()
                f.replay()
                mid.record()
                if backward:
                    b.replay()
                right.record()
            events[-1][-1].synchronize()
            if j >= 4:
                sums = [sum(a.elapsed_time(m) for a, m, _ in events) * 1000 / (12 * n)]
                if backward:
                    sums.append(
                        sum(m.elapsed_time(z) for _, m, z in events) * 1000 / (12 * n)
                    )
                times[f"{n}_{int(backward)}"][k].append(sums)
    for key, arm in times.items():
        print(
            key,
            sorted(
                (round(median(r[0] for r in rows), 4), k) for k, rows in arm.items()
            )[:3],
            flush=True,
        )
    return {
        "source": {
            **slots.sources(),
            Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "cutlass": cutlass.__version__,
        "reverse": reverse,
        "peak": torch.cuda.max_memory_allocated(),
        "setup": setup,
        "seconds": perf_counter() - start,
        "us": times,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args.reverse, args.smoke)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
