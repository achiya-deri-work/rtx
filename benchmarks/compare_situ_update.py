"""H128 expert gradient accumulation through a complete FP32-master AdamW update."""

import argparse
import gc
import json
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_step import SiTUExpertStep

from .compare_situ_backward import ORDERS
from .compare_situ_mx import inputs
from .compare_situ_step import dynamic, schedules
from .score_nvfp4_goal import quantile


def workload(shape, count):
    (x, gu, down, v), ids, inv, dy = inputs(shape)
    batches = []
    with torch.no_grad():
        for j in range(count):
            # Preserve the per-token route simplex while varying all inputs.
            weights = torch.randn_like(inv, dtype=v.dtype).softmax(-1)
            slots = (
                torch.empty_like(v)
                .view(-1)
                .scatter_(0, inv.flatten(), weights.flatten())
            )
            route = (
                (ids + j) % len(x),
                slots.view_as(v).requires_grad_(),
                inv.roll(j, 0),
            )
            batches.append(
                (
                    torch.randn_like(x, requires_grad=True),
                    route,
                    torch.randn_like(dy) * 0.01 / count,
                )
            )
    return [gu.detach(), down.detach()], batches


def capture(arm, plan, initial, batches, reuse, cast=False, fused=False):
    gu, down = params = [w.clone().requires_grad_() for w in initial]
    masters = [w.float().requires_grad_() for w in initial]
    opt = torch.optim.AdamW(
        masters,
        lr=3e-4,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        fused=True,
        capturable=True,
    )
    step = SiTUExpertStep(gu, down, schedule=plan) if reuse else nullcontext()

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def micro(x, route):
        return step(x, route) if reuse else dynamic(arm, plan, x, gu, down, route)

    def update():
        opt.zero_grad(set_to_none=True)
        if cast and not fused:
            with torch.no_grad():
                torch._foreach_copy_(params, masters)
        with step.from_masters(*masters) if fused else step:
            for x, route, dy in batches:
                y = micro(x, route)
                dx, dg, dw, dv = torch.autograd.grad(y, (x, gu, down, route[1]), dy)
                for p, g in zip(masters, (dg, dw), strict=True):
                    if p.grad is None:
                        p.grad = g.float()
                    else:
                        p.grad.add_(g)
        opt.step()
        if not cast:
            with torch.no_grad():
                torch._foreach_copy_(params, masters)
        return y, dx, dv

    for _ in range(2):
        update()
    # Restore before capture. Every arm starts from the same parameters and zero state.
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p, m, w in zip(params, masters, initial, strict=True):
            p.copy_(w)
            m.copy_(w)
            for t in opt.state[m].values():
                t.zero_()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y, dx, dv = update()
    scratch = torch.cuda.max_memory_allocated() - base
    values = [y, dx, dv, *params, *masters]
    for p in masters:
        values.extend([p.grad, *opt.state[p].values()])
    return graph, values, scratch


def compare(idx, count, repeats, cast=False):
    modes = ("copy", "cast") if cast else ("dynamic", "reuse")
    shape, plans = schedules(idx)
    initial, batches = workload(shape, count)
    graphs = {}
    for arm, plan in plans.items():
        for mode in modes:
            graphs[arm, mode] = capture(
                arm,
                plan,
                initial,
                batches,
                cast or mode == "reuse",
                cast,
                mode == "cast",
            )
        for seed in (811, 812, 813):
            states = []
            for mode in modes:
                torch.manual_seed(seed)
                g, values, _ = graphs[arm, mode]
                g.replay()
                states.append([*values, torch.cuda.get_rng_state()])
            for a, b in zip(*states, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        for param, start in zip(graphs[arm, modes[1]][1][3:5], initial, strict=True):
            assert not torch.equal(param, start)
        print(shape, arm, "exact", flush=True)
    groups = []
    for i, order in enumerate(("AB" * 4, *ORDERS)):
        if i > 1:
            time.sleep(4)
        obs = {a + "_" + m: [] for a, m in graphs}
        seen = {"A": 0, "B": 0}
        for j, label in enumerate(order):
            mode = modes[0 if label == "A" else 1]
            # The same occurrence of each label consumes the same random draws.
            torch.manual_seed(900 + i * 10 + seen[label])
            seen[label] += 1
            arms = ("mx", "nv") if (j + i) % 2 == 0 else ("nv", "mx")
            for arm in arms:
                graph = graphs[arm, mode][0]
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(repeats):
                    graph.replay()
                end.record()
                end.synchronize()
                obs[arm + "_" + mode].append(start.elapsed_time(end) / repeats)
        if i:
            groups.append(obs)

    def ratio(a, b):
        return [median(g[a]) / median(g[b]) for g in groups]

    ratios = {a: ratio(a + "_" + modes[0], a + "_" + modes[1]) for a in plans}
    ratios.update({m: ratio("mx_" + m, "nv_" + m) for m in modes})
    for _, vals, _ in graphs.values():
        assert all(t.isfinite().all().item() for t in vals)
    print(shape, ratios, flush=True)
    return {
        "shape": shape,
        "count": count,
        "cast_before_forward": cast,
        "repeats": repeats,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "groups": groups,
        "ratios": ratios,
        "capture_peak_extra_bytes": {a + "_" + m: r[2] for (a, m), r in graphs.items()},
        "ms_p50_p95_p99": {
            k: [
                quantile([t for g in groups for t in g[k]], p)
                for p in (0.5, 0.95, 0.99)
            ]
            for k in groups[0]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("indices", nargs="+", type=int, choices=range(8))
    parser.add_argument("--count", type=int, choices=(2, 4), default=4)
    parser.add_argument("--cast", action="store_true")
    args = parser.parse_args()
    records = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in args.indices:
            torch.compiler.reset()
            gc.collect()
            records.append(compare(idx, args.count, 4, args.cast))
            args.output.write_text(
                json.dumps(records, indent=1, allow_nan=False) + "\n"
            )
