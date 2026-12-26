"""Attribute dynamic H128 expert timings on current full balanced schedules."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from rtx.experimental_situ_eden import _peaks
from rtx.experimental_situ_moe import SiTUExpertSchedule, _square_weights

from .compare_situ_mx import capture, inputs, oracle, screen
from .compare_situ_step import dynamic, schedules


def collect(
    idx,
    partner=False,
    gradient=False,
    current=False,
    overlap=False,
    block_max=False,
    joint_scatter=False,
):
    shape, plans = schedules(idx, wide=True)
    plans["nv"] = replace(plans["nv"], grouped_scales=True)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    report = {"shape": shape, "mx": plans["mx"].to_dict(), "nv": asdict(plans["nv"])}
    if current or overlap or block_max:
        from .compare_situ_pack_tiles import registered_tiles

        x_tile, z_tile = registered_tiles(idx)
        plans["nv"] = replace(
            plans["nv"],
            x_tile=x_tile,
            z_tile=z_tile,
            scatter_dy=True,
            dy_tile="64x64x256",
            gate="register" if idx == 5 else plans["nv"].gate,
        )
        report["nv"] = asdict(plans["nv"])
        if overlap or block_max:
            plans["overlap"] = replace(
                plans["nv"],
                weights_first=True,
                overlap_scan="down" if idx == 3 else "gate",
            )
            report["overlap"] = asdict(plans["overlap"])
        if block_max:
            plans["cta"] = replace(
                plans["overlap"], overlap_scan=plans["overlap"].overlap_scan + "_cta"
            )
            report["cta"] = asdict(plans["cta"])
            del plans["nv"], report["nv"]
    if partner or gradient:
        from .compare_situ_pack_tiles import registered_tiles

        x_tile, z_tile = registered_tiles(idx)
        plans["partner"] = replace(plans["nv"], x_tile=x_tile, z_tile=z_tile)
        report["partner"] = asdict(plans["partner"])
    if gradient:
        plans["scatter_dy"] = replace(plans["partner"], scatter_dy=True)
        plans["token"] = replace(plans["partner"], dy_tile="64x64x256")
        plans["direct"] = replace(plans["token"], scatter_dy=True)
        for name in ("scatter_dy", "token", "direct"):
            report[name] = asdict(plans[name])
    if joint_scatter:
        path = Path("docs/nvfp4_goal/joint_scatter/jreg0.json")
        row = next(r for r in json.loads(path.read_text()) if r["shape"] == list(shape))
        if row["mx"] != json.loads(json.dumps(report["mx"])):
            raise ValueError("Expected the same MXFP8 control as the paired timings")
        plans["joint"] = SiTUExpertSchedule(**row["nv"])
        plans["nv"] = replace(plans["joint"], joint_scatter=False)
        for arm in ("nv", "joint"):
            report[arm] = asdict(plans[arm])
    for key, plan in plans.items():

        def operation(x, gu, w, v, key=key, plan=plan):
            return dynamic(key, plan, x, gu, w, (ids, v, inv))

        if joint_scatter:
            torch.compiler.reset()
            torch.manual_seed(321)
        graphs[key] = capture(operation, args, dy)
        report[key + "_screen"] = screen(graphs[key], ref)
        if joint_scatter:
            torch.cuda.synchronize()
            start = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            f, b = graphs[key][:2]
            for _ in range(12):
                f.replay()
                b.replay()
            torch.cuda.synchronize()
            report[key + "_replay_bytes"] = {
                "peak_above_live": torch.cuda.max_memory_allocated() - start,
                "live_delta": torch.cuda.memory_allocated() - start,
            }
        print(idx, key, shape, report[key + "_screen"][0], flush=True)
    if joint_scatter:
        torch.testing.assert_close(
            graphs["joint"][2:], graphs["nv"][2:], rtol=0, atol=0
        )
    return graphs, (args, ids, inv, dy), report


def counters(idx):
    shape, plans = schedules(idx, wide=True)
    args, *_ = inputs(shape)
    e = shape[0]
    p = plans["nv"]
    x, g, w = [a.detach() for a in args[:3]]
    g, w = g.flatten(0, 1), w.flatten(0, 1)

    def run():
        r, ones, factors = _peaks(x, g, w, 0.5, True, e, False)
        a = _square_weights(g, factors[1:2], e, True, True, p.dx_panel)
        b = _square_weights(w, factors[3:], e, False, True, p.down_panel)
        return r, ones, a, b

    for _ in range(8):
        run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def joint_counters(idx):
    """Replay one current training step after checking it against the oracle."""
    shape, _ = schedules(idx, wide=True)
    path = Path("docs/nvfp4_goal/joint_scatter/jreg0.json")
    row = next(r for r in json.loads(path.read_text()) if r["shape"] == list(shape))
    plan = SiTUExpertSchedule(**row["nv"])
    args, ids, inv, dy = inputs(shape)

    def operation(x, gu, w, v):
        return dynamic("nv", plan, x, gu, w, (ids, v, inv))

    torch.manual_seed(321)
    graphs = capture(operation, args, dy)
    print(shape, screen(graphs, oracle(args, ids, inv, dy)), flush=True)
    f, b = graphs[:2]
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    f.replay()
    b.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--counters", action="store_true")
    modes.add_argument("--partner", action="store_true")
    modes.add_argument("--gradient", action="store_true")
    modes.add_argument("--current", action="store_true")
    modes.add_argument("--overlap", action="store_true")
    modes.add_argument("--block-max", action="store_true")
    modes.add_argument("--joint-scatter", action="store_true")
    modes.add_argument("--joint-counters", action="store_true")
    a = p.parse_args()
    if a.counters or a.joint_counters:
        if len(a.indices) != 1:
            p.error("Capture one counter workload at a time")
        if a.joint_counters:
            with torch.cuda.stream(torch.cuda.Stream()):
                joint_counters(a.indices[0])
        else:
            counters(a.indices[0])
        return
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        live = {}
        for idx in a.indices:
            torch.compiler.reset()
            live[idx] = collect(
                idx,
                a.partner,
                a.gradient,
                a.current,
                a.overlap,
                a.block_max,
                a.joint_scatter,
            )
        a.out.write_text(
            json.dumps({i: v[2] for i, v in live.items()}, indent=2) + "\n"
        )
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for idx, (graphs, _, _) in live.items():
            for _ in range(12):
                for name, (f, b, *_) in graphs.items():
                    for phase, g in (("f", f), ("b", b)):
                        with torch.cuda.nvtx.range(f"situ_{idx}_{name}_{phase}"):
                            g.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
