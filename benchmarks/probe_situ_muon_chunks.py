"""Measure whether smaller H128 Muon working sets offset extra launches."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import probe_situ_h128_muon as probe
from .situ_h128_muon import Schedule, solve


def screen(width, down, collect):
    step, reset, state, grad, _clip = probe.fixture(width, down, collect)
    matrices = grad.numel() // (128 * width)
    schedule = Schedule(gram_k=32)
    graphs = {}
    for size in (0, 128, 96, 80, 64, 48, 32):
        if size >= matrices:
            continue
        with patch.object(probe, "solve", partial(solve, chunk=size)):
            graphs[size] = probe.capture(step, schedule)
        reset()
        for _ in range(3):
            graphs[size].replay()
        if not size:
            ref = [t.clone() for t in state]
        else:
            for t, prev in zip(state, ref, strict=True):
                assert torch.equal(t, prev)
    samples = {s: [] for s in graphs}
    for i in range(18):
        for key in list(graphs)[:: -1 if i % 2 else 1]:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(16):
                graphs[key].replay()
            b.record()
            b.synchronize()
            if i >= 2:
                samples[key].append(a.elapsed_time(b) / 16)
    print(
        width,
        down,
        collect,
        {s: round(median(t), 5) for s, t in samples.items()},
        flush=True,
    )
    return samples


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    probe.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = {
            f"{w}_{part}_{kind}": screen(w, part == "down", kind == "nv")
            for w in (768, 1024)
            for part in ("gate", "down")
            for kind in ("nv", "mx")
        }
    with args.path.open("x") as f:
        json.dump(
            {
                "device": str(torch.cuda.get_device_properties(0).uuid),
                "torch": str(torch.__version__),
                "results": results,
            },
            f,
            allow_nan=False,
        )
