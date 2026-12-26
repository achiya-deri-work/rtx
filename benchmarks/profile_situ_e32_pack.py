"""Stage trace of E32 current, per-bank and joint optimizer weight packing."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from . import compare_situ_e32_pack as task


def trace(run, traffic):
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(30):
            traffic.add_(1.0)
            for graph in run.graphs:
                traffic[:128].zero_()
                graph.replay()
            traffic[:128].zero_()
        torch.cuda.synchronize()
    events = sorted(
        (e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    markers = [i for i, e in enumerate(events) if e.name.startswith("Memset")]
    assert len(markers) == 120
    result = {}
    for i, phase in enumerate(("forward", "backward", "adamw")):
        samples = []
        for j in range(4, 30):
            lo, hi = markers[4 * j + i : 4 * j + i + 2]
            rows = events[lo + 1 : hi]
            kernels = sorted((e.name, e.device_time_total) for e in rows)
            samples.append(kernels)
        data = []
        for kernel in zip(*samples, strict=True):
            names, vals = zip(*kernel, strict=True)
            assert len(set(names)) == 1
            data.append({"kernel": names[0][:170], "us": median(vals), "samples": vals})
        result[phase] = data
    return result


def run():
    transfer = task.screen.trace.transfer
    work = task.base.pub.inputs(transfer.CASES[0])
    plans = transfer.plans(0)
    ref = task.base.pub.oracle(*work)
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    records = {}
    for k in task.KEYS:
        torch.manual_seed(708)
        arm = task.build(k, plans, work, ref)
        arm.opt.restore(work[0][1:3])
        for _ in range(5):
            arm.replay()
        task.base.valid(arm)
        records[k] = trace(arm, traffic)
        task.base.valid(arm)
        print(k, {p: len(l) for p, l in records[k].items()}, flush=True)
    return {
        "sources": task.sources(0),
        "profile": task.tuned.signature(Path(__file__)),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "arms": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        d = run()
    with a.out.open("x") as f:
        json.dump(d, f, allow_nan=False)
