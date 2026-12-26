"""Compare MXFP8 and NVFP4 routed SiTU with matched H128 training weight reuse."""

import argparse
import json
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from rtx.experimental_mxfp8_glu import saved_situ_experts
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts
from rtx.experimental_situ_step import _apply, _pack, _schedule

from .compare_situ_joined import replay
from .compare_situ_mx import (
    capture,
    cases,
    inputs,
    measure,
    mx_experts,
    oracle,
    screen,
    speed,
)
from .probe_situ_weight_reuse import WithRefresh


def schedules(idx, wide=False):
    shape, _ = cases("moe")[idx]
    root = Path("docs/nvfp4_goal")
    row = next(
        r
        for r in json.loads((root / "moe.json").read_text())["rows"]
        if tuple(r["shape"]) == shape
    )
    nv = row["trials"]["nv"][row["selected"]["nv"]]["config"] | {
        "scatter_input": True,
        "down_panel": {1: 384, 2: 256, 3: 384, 4: 256, 6: 512, 7: 128}.get(idx, 0),
        "weights_first": idx in (2, 3),
    }
    if wide:
        nv.update(adjoint="paired_wide", packed_gather=True)
    return shape, {
        "mx": mx_experts(row["selected"]["mx"], shape[1]),
        "nv": SiTUExpertSchedule(**nv),
    }


def dynamic(arm, plan, x, gu, down, route):
    if arm == "mx":
        return saved_situ_experts(x, gu, down, route, config=plan)
    return situ_eden_routed_experts(
        x,
        gu,
        down,
        route,
        schedule=plan,
        rotation_size=16,
        square_weights=True,
        route_gradient="hidden",
    )


def prepare(arm, plan, data, ref, pack=_pack):
    args, ids, inv, dy = data
    _, gu, w, _ = args
    plan = _schedule(gu, w, plan)
    t = time.monotonic()

    def ordinary(x, gu, down, v):
        return dynamic(arm, plan, x, gu, down, (ids, v, inv))

    baseline = capture(ordinary, args, dy)
    pack(gu, w, plan)
    refresh = torch.cuda.CUDAGraph()
    with torch.cuda.graph(refresh, stream=torch.cuda.current_stream()):
        packed = pack(gu, w, plan)
    refresh.replay()

    def reused(x, gu, down, v):
        return _apply(x, gu, down, (ids, v, inv), plan, packed)

    g = capture(reused, args, dy)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - t
    ms, scores = screen(g, ref)
    return (baseline, refresh, packed, g), {
        "config": asdict(plan) if arm == "nv" else plan.to_dict(),
        "capture_s": elapsed,
        "packed_bytes": sum(a.nbytes for a in packed),
        "screen_ms": ms,
        "cosine_rel_l2": scores,
    }


def compare(idx, periods, trace=False, wide=False, cast=False):
    shape, plans = schedules(idx, wide)
    data = inputs(shape)
    args, ids, inv, dy = data
    ref = oracle(*data)
    records = {}
    masters = tuple(a.detach().float() for a in args[1:3]) if cast else None
    report = {
        "shape": shape,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "refresh_in_forward": True,
        "master_cast_in_forward": cast,
        "exact_replay_seeds": [700, 701],
        "arms": {},
    }
    for name, p in plans.items():
        records[name], report["arms"][name] = prepare(
            name, p, data, ref, partial(_pack, masters=masters)
        )
        print(shape, name, report["arms"][name]["screen_ms"], flush=True)
    for seed in report["exact_replay_seeds"]:
        torch.manual_seed(seed)
        with torch.no_grad():
            for a, sd in zip(args[:3], (1.0, 0.02, 0.02), strict=True):
                a.normal_(std=sd)
            if masters is not None:
                for master, param in zip(masters, args[1:3], strict=True):
                    master.normal_(std=0.02)
                    param.copy_(master)
            dy.normal_(std=0.01)
            # Rotate token IDs per route group without changing slot weights.
            ids.add_(1).remainder_(args[0].size(0))
            inv.copy_(inv.roll(1, 0))
        for base, refresh, _, g in records.values():
            torch.manual_seed(seed)
            replay(base)
            state = torch.cuda.get_rng_state()
            torch.manual_seed(seed)
            if masters is not None:
                with torch.no_grad():
                    for param in args[1:3]:
                        param.fill_(float("nan"))
            refresh.replay()
            if masters is not None:
                for master, param in zip(masters, args[1:3], strict=True):
                    torch.testing.assert_close(param, master.bfloat16(), atol=0, rtol=0)
            replay(g)
            for a, b in zip(
                [base[2], *base[3], state],
                [g[2], *g[3], torch.cuda.get_rng_state()],
                strict=True,
            ):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    if trace:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for _ in range(12):
            for name, (_, refresh, _, g) in records.items():
                for phase, graph in (("refresh", refresh), ("f", g[0]), ("b", g[1])):
                    with torch.cuda.nvtx.range(f"situ_{idx}_{name}_{phase}"):
                        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        yield report
        return
    for period in periods:
        arms = {
            name: (WithRefresh(refresh, g[0], period), *g[1:])
            for name, (_, refresh, _, g) in records.items()
        }
        obs = measure(arms, ("mx", "nv"), 12)
        ratios, gain = speed(obs["groups"])
        print("speed", shape, period, gain, flush=True)
        yield dict(**report, period=period, **obs, ratios=ratios, speedup=gain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("indices", nargs="+", type=int, choices=range(8))
    parser.add_argument(
        "--periods", type=int, nargs="+", default=[2, 4], choices=(1, 2, 3, 4, 6, 12)
    )
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--cast", action="store_true")
    options = parser.parse_args()
    if options.trace and len(options.indices) != 1:
        parser.error("Trace a single shape per process")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in options.indices:
            torch.compiler.reset()
            for result in compare(
                idx, options.periods, options.trace, options.wide, options.cast
            ):
                rows.append(result)
                options.output.write_text(
                    json.dumps(rows, allow_nan=False, indent=1) + "\n"
                )
