"""Screen one-use K stages and reuse of their memory for BF16 stores on SM120."""

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.kernels.eden_projection import HandoffPack

from . import probe_projection_cooperative as coop
from .probe_projection_handoff import P, build, gemm


@lru_cache(maxsize=32)
def compile_overlay(load, m, n, stages, fixed):
    reuse = m * n * stages > 8192
    if load not in ("parallel", "async") or m * n * stages > 16384:
        raise ValueError("Invalid store size or transfer")

    class Overlay(coop.AsyncWave):
        wait_for_pack = True
        reuse_a = reuse
        fixed_output = fixed

        def __init__(self, p, c, ab, epi, slots):
            super().__init__(p, c, ab, (64, 64), 2)
            self.epi_tile = epi
            self.epi_stage = slots

    with patch.object(coop, "AsyncWave", Overlay):
        return coop.compile_cooperative.__wrapped__(P, 128, 4, (m, n), stages, load)


def schedules():
    for load in ("parallel", "async"):
        for m, n, stages in (
            (64, 64, 2),
            (128, 128, 1),
            (128, 64, 2),
            (64, 128, 2),
            (64, 64, 4),
        ):
            for fixed in (True, False):
                yield load, m, n, stages, fixed


@torch.inference_mode()
def screen(load, copies, quick):
    torch.manual_seed(711)
    x = torch.randn(P.m, P.k, device="cuda").bfloat16()
    w = torch.randn(P.n, P.k, device="cuda").mul_(0.02).bfloat16()
    pack = HandoffPack(512, True)
    arms = {"handoff": build(x, w, pack, gemm(4, True), copies)}
    for spec in schedules():
        if spec[0] != load or (quick and spec[1:3] != (128, 128)):
            continue
        key = "_".join(map(str, spec))
        print("build", key, flush=True)
        arms[key] = build(x, w, pack, compile_overlay(*spec), copies)
    for scale in (0.0, 1e-4, 0.3, 1.0, 4.0, 1.0):
        x.normal_(std=scale)
        w.normal_(std=0.02)
        for name, (graph, out) in arms.items():
            out[-1].view(torch.uint8).fill_(99 if name == "handoff" else 77)
            graph.replay()
            for a, b in zip(out, arms["handoff"][1], strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                    name,
                    scale,
                )
    rng = random.Random(772)
    times = {key: [] for key in arms}
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for j in range(24):
        for key in rng.sample(list(arms), len(arms)):
            g = arms[key][0]
            g.replay()
            a.record()
            for _ in range(128 // copies):
                g.replay()
            b.record()
            b.synchronize()
            if j >= 4:
                times[key].append(a.elapsed_time(b) * 1000 / 128)
    print(sorted((round(median(t), 3), key) for key, t in times.items()), flush=True)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "copies": copies,
        "transfer": load,
        "us": times,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--load", choices=("parallel", "async"), default="parallel")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--copies", type=int, choices=(1, 8), default=8)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        a.out.write_text(
            json.dumps(screen(a.load, a.copies, a.quick), indent=2, allow_nan=False)
        )
