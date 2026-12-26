"""Nsight node replays for dense joined packs and dynamic H128 experts."""

import argparse
import json
from pathlib import Path

import torch

from .compare_situ_mx import candidate, capture, cases, inputs, oracle, screen


def plan_for(kind, idx):
    root = Path("docs/nvfp4_goal")
    shape, plan = cases(kind)[idx]
    data = json.loads((root / (kind + ".json")).read_text())
    row = next(r for r in data["rows"] if tuple(r["shape"]) == shape)
    if kind == "dense":
        record = next(
            r
            for r in json.loads((root / "densejoin.json").read_text())
            if tuple(r["shape"]) == shape
        )
        plan = record["arms"]["nv"]["config"]
    else:
        plan = plan | {
            "scatter_input": True,
            "down_panel": {3: 384, 6: 512}.get(idx, 0),
        }
    return shape, plan, row["selected"]


def trace(kind, indices, output):
    hold = []
    summaries = []
    for idx in indices:
        torch.compiler.reset()
        shape, plan, selected = plan_for(kind, idx)
        args, ids, inv, dy = inputs(shape)
        ref = oracle(args, ids, inv, dy)
        graphs = {}
        summary = {"shape": shape, "idx": idx, "kind": kind}
        for arm in ("mx", "nv"):
            fn, cfg = candidate(
                kind,
                arm,
                plan,
                selected[arm] if kind == "moe" or arm == "mx" else 0,
                ids,
                inv,
                rotation_size=16,
            )
            g = graphs[arm] = capture(fn, args, dy)
            ms, checks = screen(g, ref)
            print(idx, arm, ms, flush=True)
            summary[arm] = {"ms": ms, "cosine_rel_l2": checks, "config": cfg}
        summaries.append(summary)
        hold.append((idx, graphs, args, ids, inv, dy))
    output.write_text(json.dumps(summaries, allow_nan=False, indent=1) + "\n")
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for idx, graphs, *_ in hold:
        for _ in range(12):
            for name, (f, b, *_) in graphs.items():
                for phase, graph in (("f", f), ("b", b)):
                    with torch.cuda.nvtx.range(f"situ_{idx}_{name}_{phase}"):
                        graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def derivative(wide):
    """Single warm derivative replay under Nsight Compute, outside the phase timers."""
    from rtx.experimental_situ_eden import _alloc
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.situ_eden_adjoint import Derivative

    torch.manual_seed(713)
    m, h = 4096, 1280
    z = torch.randn(m, h, device="cuda") * 0.01
    pre = torch.randn(m, h, 2, device="cuda", dtype=torch.bfloat16)
    sx, sw = torch.rand(2, 128, device="cuda")
    eq = torch.rand(m, device="cuda")
    op = Derivative(
        direction="paired",
        width=32,
        vpl=16,
        threads=256,
        rotation_size=16,
        refine=True,
        capacity=m,
        wide_loads=wide,
    )
    out = [*_alloc(z, m, 2 * h, True), *_alloc(z, 2 * h, m, True)]

    def run():
        launch(op, m, h, z, eq, pre, sx, sw, *out)

    for _ in range(10):
        run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("dense", "moe", "derivative"))
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("indices", nargs="*", type=int)
    p.add_argument("--wide", action="store_true")
    a = p.parse_args()
    if a.kind == "derivative":
        if a.output or a.indices:
            p.error("Derivative probe accepts only --wide")
        derivative(a.wide)
    else:
        if not a.output or not a.indices or a.wide:
            p.error("Specify output and case indices for node replays")
        with torch.cuda.stream(torch.cuda.Stream()):
            trace(a.kind, a.indices, a.output)
