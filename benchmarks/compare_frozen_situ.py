"""Compare packed-weight SiTU expert inference on fixed balanced assignments."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

from rtx._frozen_situ import ForwardPlan, FrozenMX, FrozenNV
from rtx.models.decoder import situ_glu

from .compare_situ_inference import SHAPES as SMALL
from .compare_situ_inference import capture, measure
from .compare_situ_mx import inputs, mx_experts

SHAPES = (
    *SMALL,
    (60, 128, 4, 768, 256),
    (60, 512, 4, 768, 256),
    (100, 128, 4, 1024, 256),
    (100, 512, 4, 1024, 256),
)


@torch.inference_mode()
def profile(shape):
    """Isolated trace. Use the winning controls from the six-shape comparison."""
    (x, gu, w, v), ids, inv, _ = inputs(shape)
    rows = []
    for arm in ("mx", "nv"):
        args = x, ids, v, inv
        if arm == "mx":
            module = FrozenMX(gu, w, mx_experts(1, shape[1]))
        else:
            module = FrozenNV(gu, w, square_weights=shape[-1] == 128)
            args += (ForwardPlan("tma", shape[1] % 128 == 0),)
        graph, output = capture(module, args)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as trace:
            for _ in range(24):
                graph.replay()
            torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        events = defaultdict(list)
        for event in trace.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                events[event.name].append(event.device_time_total)
        if not events:
            raise RuntimeError("CUDA trace contains no kernel timings")
        nodes = [
            {"kernel": key[:95], "count": len(ts), "median_us": round(median(ts), 3)}
            for key, ts in events.items()
        ]
        rows.append({"shape": shape, "arm": arm, "nodes": nodes})
    return rows


@torch.inference_mode()
def compare(shape):
    (x, gu, w, v), ids, inv, _ = inputs(shape)
    z = situ_glu(*(x.float()[ids] @ gu.float().mT).chunk(2, -1), 4.0, 25.0)
    ref = ((z @ w.float().mT) * v[..., None]).flatten(0, 1)[inv].sum(1)
    args = x, ids, v, inv
    trials = {"mx": [], "nv": []}
    graphs = {}
    stats = {}
    for i in range(2):
        for arm in ("mx", "nv") if i == 0 else ("nv", "mx"):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if arm == "mx":
                config = mx_experts(i, shape[1])
                net = FrozenMX(gu, w, config)
                params = args
                cfg = config.to_dict()
            else:
                net = FrozenNV(gu, w, square_weights=shape[-1] == 128)
                plan = ForwardPlan(("tma", "pingpong")[i], shape[1] % 128 == 0)
                params = (*args, plan)
                cfg = vars(plan)
            torch.cuda.synchronize()
            setup = time.perf_counter() - start
            start = time.perf_counter()
            graph, y = capture(net, params)
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - start
            err = ((y - ref).norm() / ref.norm()).item()
            if not err < (0.15 if arm == "mx" else 0.55):
                raise ValueError((shape, arm, err))
            trials[arm].append(
                {
                    "setup_s": setup,
                    "capture_s": compile_s,
                    "rel_l2": err,
                    "packed_bytes": sum(
                        t.numel() * t.element_size() for t in net.buffers()
                    ),
                    "config": cfg,
                }
            )
            graphs[arm, i] = graph, net, y
            stats[arm, i] = []
    for _ in range(5):
        for k, (g, *_) in graphs.items():
            begin, end = (torch.cuda.Event(enable_timing=True) for i in range(2))
            begin.record()
            for _ in range(32):
                g.replay()
            end.record()
            end.synchronize()
            stats[k].append(begin.elapsed_time(end) / 32)
    for (a, i), times in stats.items():
        trials[a][i]["ms"] = median(times)
    selected = {a: min(range(2), key=lambda i: trials[a][i]["ms"]) for a in trials}
    timing = measure(
        {
            label: graphs[a, selected[a]][0]
            for label, a in zip("AB", trials, strict=True)
        },
        32,
    )
    print(shape, selected, timing["ms"], timing["speedup"], flush=True)
    return {"shape": shape, "selected": selected, "trials": trials, **timing}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--nodes", action="store_true")
    a = p.parse_args()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "A": "frozen_mx",
        "B": "frozen_nv",
        "rows": [],
    }
    if a.nodes:
        with torch.cuda.stream(torch.cuda.Stream()):
            rows = []
            for i in a.indices:
                torch.compiler.reset()
                rows.extend(profile(SHAPES[i]))
            a.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        raise SystemExit
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            torch.compiler.reset()
            report["rows"].append(compare(SHAPES[i]))
            a.output.write_text(json.dumps(report, allow_nan=False) + "\n")
