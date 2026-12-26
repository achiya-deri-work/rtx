"""Compare multi-stream critical paths after E32 backward co-tuning."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_situ_e32 as task


def profile(arm, traffic):
    f, b, u = arm.graphs
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for _ in range(30):
            traffic.add_(1.0)
            f.replay()
            traffic[:128].zero_()
            b.replay()
            traffic[:128].zero_()
            u.replay()
        torch.cuda.synchronize()
    events = sorted(
        (e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    markers = [i for i, e in enumerate(events) if e.name.startswith("Memset")]
    assert len(markers) == 60, len(markers)
    names = {}
    windows = []
    for i in range(8, 60, 2):
        start, end = markers[i : i + 2]
        t = events[start].time_range.end
        entries = []
        for e in events[start + 1 : end]:
            k = names.setdefault(e.name, len(names))
            entries.append(
                (
                    k,
                    int(e.device_resource_id),
                    e.time_range.start - t,
                    e.time_range.end - t,
                )
            )
        windows.append(entries)
    return {"names": list(names), "windows": windows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        s = task.screen
        base = s.base
        work = base.pub.inputs(s.trace.transfer.CASES[0])
        ref = base.pub.oracle(*work)
        traffic = torch.zeros(64 * 1024**2, device="cuda")
        arms = {}
        for k in ("current", task.PLAN) if not a.reverse else (task.PLAN, "current"):
            arm = s.build(k, s.trace.transfer.plans(0), work, ref)
            arm.opt.restore(work[0][1:3])
            for _ in range(6):
                arm.replay()
            arms[k] = profile(arm, traffic)
            base.valid(arm)
        d = {
            "arms": arms,
            "sources": task.sources(0),
            "device": str(torch.cuda.get_device_properties(0).uuid),
        }
        with a.out.open("x") as f:
            json.dump(d, f, allow_nan=False)
