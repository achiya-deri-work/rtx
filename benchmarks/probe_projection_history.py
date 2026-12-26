"""Condition one-call projection timing on the preceding complete training pair.

A de Bruijn cycle gives every ordered pair of arms exactly once, including
self transitions. Homogeneous batches retain the normal isolated protocol.
"""

import argparse
import json
import random
import time
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from . import compare_projection_turns as job
from .compare_situ_backward import ORDERS

KEYS = ("mx", "dw_first", "dx_first", "serial")
CYCLE = (0, 0, 1, 0, 2, 0, 3, 1, 1, 2, 1, 3, 2, 2, 3, 3)


def sequence(seed, reverse):
    keys = list(KEYS)
    rng = random.Random(seed)
    rng.shuffle(keys)
    cycle = [keys[i] for i in CYCLE]
    j = rng.randrange(len(cycle))
    cycle = cycle[j:] + cycle[:j]
    if reverse:
        cycle.reverse()
    return cycle


def capture(k, inputs):
    if k == "mx":
        return job.capture("mx", inputs, (1,))[1]
    torch.compiler.reset()
    cfg = dict(job.registered.CONFIG, parallel=k)
    fn = partial(job.registered.direct_projection, fwd=job.FRONT_PACK.key, **cfg)
    return job.depth.capture_set(fn, inputs, (1,))[1]


@torch.no_grad()
def check(arms, inputs, seed):
    torch.manual_seed(seed)
    x, w, dy = inputs[0]
    x.normal_()
    w.normal_(std=0.02)
    dy.normal_(std=0.01)
    state = torch.cuda.get_rng_state()
    for k in KEYS:
        torch.cuda.set_rng_state(state)
        f, b, out, g = arms[k]
        f.replay()
        assert torch.equal(state, torch.cuda.get_rng_state())
        b.replay()
        values = (*out, *g[0])
        assert all(t.isfinite().all() for t in values)
        end = torch.cuda.get_rng_state()
        if k == "mx":
            assert torch.equal(state, end)
        elif k == "dw_first":
            assert not torch.equal(state, end)
            ref = values
            expected = end
        else:
            assert torch.equal(end, expected)
            assert all(
                torch.equal(v.view(torch.uint8), r.view(torch.uint8))
                for v, r in zip(values, ref, strict=True)
            )


def batch(arms, keys):
    events = [
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in keys
    ]
    for key, (a, m, z) in zip(keys, events, strict=True):
        f, b = arms[key][:2]
        a.record()
        f.replay()
        m.record()
        b.replay()
        z.record()
    events[-1][2].synchronize()
    return [
        [k, a.elapsed_time(m) * 1000, m.elapsed_time(z) * 1000]
        for k, (a, m, z) in zip(keys, events, strict=True)
    ]


def run(reverse):
    torch.manual_seed(1411)
    inputs = [
        tuple(
            torch.randn(rows, 512, device="cuda")
            .mul_(s)
            .bfloat16()
            .requires_grad_(j < 2)
            for j, (rows, s) in enumerate(((4096, 1), (512, 0.02), (4096, 0.01)))
        )
    ]
    arms = {k: capture(k, inputs) for k in KEYS[:: -1 if reverse else 1]}
    check(arms, inputs, 1412)
    for k in arms:
        batch(arms, [k] * 12)
    before = torch.cuda.memory_allocated()
    result = []
    for group, order in enumerate(ORDERS):
        if group:
            time.sleep(4)
        for slot, c in enumerate(order):
            second = int((c == "B") ^ reverse)
            # Pair each NV schedule with its own MX sample. Rotate the order.
            modes = list(KEYS[1:])
            offset = (slot + group) % 3
            modes = modes[offset:] + modes[:offset]
            if reverse:
                modes.reverse()
            fixed = {
                mode: batch(arms, [mode if second else "mx"] * 12) for mode in modes
            }
            cycle = sequence(1500 + group * 8 + slot, reverse)
            # Prefix one complete cycle to remove the first-launch boundary.
            mixed = batch(arms, cycle * 7)
            result.append(
                {"group": group, "slot": slot, "fixed": fixed, "mixed": mixed}
            )
    growth = torch.cuda.memory_allocated() - before
    check(arms, inputs, 1413)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "rows": result,
        "growth": growth,
        "nv": job.FRONT_PACK.key,
        "mx": 1,
        "grad": job.registered.CONFIG,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (__file__, job.__file__, job.registered.__file__, job.depth.__file__),
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.reverse)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
