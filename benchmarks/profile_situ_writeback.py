"""Isolate backward residency on equal weights, gradients and graph replay."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from .compare_situ_adam_pack import TrainingSeeds, build, grid, pub
from .situ_backward_order import InputFirst


def measure(run, traffic, mode, repeats):
    f, b, _ = run.graphs
    clocks = []
    for _ in range(repeats):
        traffic.add_(1.0)
        f.replay()
        if mode == "cold":
            traffic.add_(1.0)
        elif mode in ("gate", "down", "both", "other"):
            for index, bank in enumerate(run.opt.banks):
                if (mode == "gate" and index) or (mode == "down" and not index):
                    continue
                tensors = bank.layouts[:2] if mode == "other" else bank.layouts[2:]
                for t in tensors:
                    t.view(torch.uint8).view(-1, 1024).amax(1)
        l, r = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        l.record()
        b.replay()
        r.record()
        clocks.append((l, r))
    clocks[-1][1].synchronize()
    return sum(l.elapsed_time(r) for l, r in clocks) * 1000 / repeats


def profile(run, traffic, cold):
    f, b, _ = run.graphs
    marker = traffic[:128]
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for _ in range(30):
            traffic.add_(1.0)
            f.replay()
            if cold:
                traffic.add_(1.0)
            marker.zero_()
            b.replay()
        torch.cuda.synchronize()
    events = sorted(
        (e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    assert events and len(events) % 30 == 0, (
        len(events),
        [e.name[:60] for e in events[:60]],
    )
    n = len(events) // 30
    out = []
    for i in range(n):
        vals = events[i::n]
        assert len({v.name for v in vals}) == 1, [v.name[:60] for v in vals]
        samples = [e.device_time_total for e in vals[4:]]
        out.append({"name": vals[0].name, "us": median(samples), "samples": samples})
    print("trace", [(r["name"][:42], round(r["us"], 2)) for r in out], flush=True)
    return out


def run(reverse, ordered):
    shape, base, _ = grid.registered(3)
    plan = replace(
        base, gate="fma", joint_scatter=True, wide_down=True, adjoint="paired_stream"
    )
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    runs = {}
    for key in ("current", "dynamic") if reverse else ("dynamic", "current"):
        rewrite = (InputFirst if ordered and key == "current" else TrainingSeeds)(
            ("routed",), share_gradient=False
        )
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            part = build(key, {"nv": plan}, work, ref)
        assert rewrite.counts["routed"] == 1
        assert rewrite.counts["input_first"] == int(ordered and key == "current")
        part.opt.restore(work[0][1:3])
        if key == "current":
            for bank in part.opt.banks:
                bank.outer.copy_(bank.next * (1 / 1536))
                bank.encode(bank.model)
        runs[key] = part
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    variants = [(key, mode) for key in runs for mode in ("immediate", "cold")]
    variants += [("current", mode) for mode in ("gate", "down", "both", "other")]
    samples = {key + "_" + mode: [] for key, mode in variants}
    for i in range(28):
        for key, mode in variants[:: (-1) ** (i + reverse)]:
            torch.manual_seed(741 + i)
            dt = measure(runs[key], traffic, mode, 8)
            if i >= 4:
                samples[key + "_" + mode].append(dt)
        for a, b in zip(
            runs["current"].values[:5], runs["dynamic"].values[:5], strict=True
        ):
            assert torch.equal(a, b)
    print("backward", {k: round(median(v), 3) for k, v in samples.items()}, flush=True)
    traces = {}
    for key, arm in runs.items():
        for cold in (False, True):
            traces[key + ("_cold" if cold else "_immediate")] = profile(
                arm, traffic, cold
            )
    return {
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "samples": samples,
        "traces": traces,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--no-peak-order", action="store_true")
    p.add_argument("--ordered", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        config.patch(reorder_for_peak_memory=not args.no_peak_order),
    ):
        data = run(args.reverse, args.ordered)
        data["ordered"] = args.ordered
        data["peak_order"] = bool(config.reorder_for_peak_memory)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
