"""Separate GPU availability at submit from CUDA graph and event overhead.

Only the fresh mode is the original gate. Reuse pre-initializes the events.
Queue also leaves stream work before (outside) the batch and checks whether
it was still running when the final event was enqueued. Unmarked joint
training supplies the complete path check. Neither graph nor RNG is altered.
"""

import argparse
import json
import os
import time
from hashlib import sha256
from pathlib import Path

import torch

from . import trace_projection_joint as job

ORDER = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")
COUNT = 12


def run(reverse):
    torch.manual_seed(951)
    inputs = tuple(
        torch.randn(n, 512, device="cuda").mul_(s).bfloat16().requires_grad_(i != 2)
        for i, (n, s) in enumerate(((4096, 1), (512, 0.02), (4096, 0.01)))
    )
    keys = ("mx", "nv")[:: -1 if reverse else 1]
    arms = {k: job.capture(k, inputs) for k in keys}
    for seed in (952, 953):
        job.boundary.check(arms, inputs, seed)
    state = torch.cuda.get_rng_state()

    def events():
        return [
            tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
            for _ in range(COUNT)
        ]

    ring = events()
    for triple in ring:
        for ev in triple:
            ev.record()
    left, right = ring[0][0], ring[-1][-1]
    right.synchronize()

    def batch(k, mode):
        f, b = arms[k]["joint" if mode == "joint" else "split"][:2]
        torch.cuda.set_rng_state(state)
        marks = events() if mode == "fresh" else ring
        if mode == "queue":
            torch.cuda._sleep(1600000)
        start = time.perf_counter_ns()
        if mode == "joint":
            left.record()
            for _ in marks:
                f.replay()
            right.record()
        else:
            for a, m, z in marks:
                a.record()
                f.replay()
                m.record()
                b.replay()
                z.record()
        us = (time.perf_counter_ns() - start) * 0.001
        pending = not marks[0][0].query()
        marks[-1][-1].synchronize()
        if mode == "joint":
            times = [[left.elapsed_time(right) * 1000 / COUNT]]
        else:
            times = [
                [
                    a.elapsed_time(m) * 1000,
                    m.elapsed_time(z) * 1000,
                    a.elapsed_time(z) * 1000,
                ]
                for a, m, z in marks
            ]
        return {
            "submit_us": us,
            "pending": pending,
            "us": times,
            "rng": sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest(),
        }

    rows = []
    modes = ("fresh", "reuse", "queue", "joint")
    before = torch.cuda.memory_allocated()
    for g, order in enumerate(("AB" * 4, *ORDER), -1):
        if g > 0:
            time.sleep(4)
        for j, letter in enumerate(order):
            k = keys[int(letter == "B")]
            idx = (j + g) % 4
            for mode in modes[idx:] + modes[:idx]:
                r = batch(k, mode)
                if g >= 0:
                    rows.append(dict(g=g, k=k, mode=mode, **r))
        print("checked", g, flush=True)
    for k in keys:
        assert len({r["rng"] for r in rows if r["k"] == k}) == 1
    job.boundary.check(arms, inputs, 954)
    return {
        "reverse": reverse,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "connections": os.getenv("CUDA_DEVICE_MAX_CONNECTIONS", "default"),
        "growth": torch.cuda.memory_allocated() - before,
        "plan": job.job.FRONT_PACK.key,
        "grad": job.job.registered.CONFIG,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    job.__file__,
                    job.boundary.__file__,
                    "rtx/kernels/projection_warp.py",
                    "rtx/kernels/pingpong.py",
                ),
            )
        },
        "rows": rows,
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
