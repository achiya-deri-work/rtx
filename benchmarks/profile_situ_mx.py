"""Replay selected SiTU schedules under Nsight Systems or test fixed outer scales."""

import argparse
import json
from pathlib import Path

import torch

from .compare_situ_mx import (
    candidate,
    capture,
    cases,
    inputs,
    measure,
    oracle,
    screen,
    speed,
)


def build(
    report, idx, fixed, scatter=False, down_panel=0, paired=False, joint_dy=False
):
    kind = report["kind"]
    shape, plan = cases(kind)[idx]
    row = next(r for r in report["rows"] if tuple(r["shape"]) == shape)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    results = {}
    variant = "fixed" if kind == "moe" else "rht16"
    if kind == "moe":
        plan = {**plan, "scatter_input": scatter, "down_panel": down_panel}
    elif down_panel or scatter:
        raise ValueError("Panels and scatter require routed experts")
    for name in ("mx", "nv", variant) if fixed else ("mx", "nv"):
        arm = "nv" if name == variant else name
        use_pair = paired and name == "rht16"
        schedule = {**plan, "adjoint_path": "paired"} if use_pair else plan
        if name == "rht16" and joint_dy:
            schedule = {**schedule, "joint_dy": True}
        fn, cfg = candidate(
            kind,
            arm,
            schedule,
            row["selected"][arm],
            ids,
            inv,
            fixed_weight_scale=name == "fixed",
            rotation_size=16 if name == "rht16" else 128,
        )
        old = row["trials"][arm][row["selected"][arm]]["config"]
        if arm == "nv" and kind == "moe":
            old = {
                "weights_first": False,
                **old,
                "scatter_input": scatter,
                "down_panel": down_panel,
            }
        if arm == "nv" and kind == "dense":
            old = {**old, "joint_dy": name == "rht16" and joint_dy}
        if use_pair:
            old = {**old, "adjoint_path": "paired"}
        assert json.loads(json.dumps(cfg)) == old
        graph = capture(fn, args, dy)
        ms, checks = screen(graph, ref)
        print(idx, name, ms, flush=True)
        graphs[name] = graph
        results[name] = {"ms": ms, "cosine_rel_l2": checks}
    return (
        graphs,
        (args, ids, inv, dy),
        {"shape": shape, "selected": row["selected"], "screen": results},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--scatter", action="store_true")
    p.add_argument("--down-panel", type=int, default=0)
    p.add_argument("--dynamic", action="store_true", help="Time dynamic weight maxima")
    p.add_argument(
        "--paired", action="store_true", help="Dense RHT16 single-pass derivative"
    )
    p.add_argument("--joint-dy", action="store_true")
    a = p.parse_args()
    report = json.loads(a.report.read_text())
    if ((a.paired or a.joint_dy) and report["kind"] != "dense") or (
        a.dynamic and report["kind"] != "moe"
    ):
        p.error("--paired requires dense and --dynamic requires moe")
    results = []
    keep = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            torch.compiler.reset()
            graphs, buf, row = build(
                report,
                idx,
                not a.trace or report["kind"] == "moe" or a.paired or a.joint_dy,
                a.scatter,
                a.down_panel,
                a.paired,
                a.joint_dy,
            )
            if a.trace:
                keep.append((idx, graphs, buf))
            else:
                pair = measure(
                    {
                        "mx": graphs["mx"],
                        "nv": graphs[
                            "nv"
                            if a.dynamic
                            else "fixed"
                            if report["kind"] == "moe"
                            else "rht16"
                        ],
                    },
                    ("mx", "nv"),
                    12,
                )
                ratios, sp = speed(pair["groups"])
                print("variant", idx, sp, flush=True)
                row.update(
                    **pair,
                    ratios=ratios,
                    speedup=sp,
                    scatter=a.scatter,
                    down_panel=a.down_panel,
                    dynamic=a.dynamic,
                    paired=a.paired,
                    joint_dy=a.joint_dy,
                )
            results.append(row)
            a.output.write_text(json.dumps(results, allow_nan=False) + "\n")
        if a.trace:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for idx, graphs, _ in keep:
                for _ in range(12):
                    for name, (f, b, *_) in graphs.items():
                        for phase, g in (("f", f), ("b", b)):
                            with torch.cuda.nvtx.range(f"situ_{idx}_{name}_{phase}"):
                                g.replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
