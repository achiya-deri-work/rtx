"""Isolate the E32 training graphs with matched input, upstream gradient and updates."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.experimental_situ_step import published_situ_experts

from . import compare_situ_floor as floor
from . import compare_situ_publish as pub
from .compare_situ_gate_pack import study
from .situ_partner_rng import TrainingSeeds
from .tune_situ_publish_split import case


def build(idx, name, work, ref, selected):
    torch.compiler.reset()
    torch.manual_seed(721)
    print(idx, name, flush=True)
    if name == "prepared":
        transfer = floor.trial.screen.trace.transfer
        assert transfer.CASES[idx] == case(idx)[0]
        return floor.screen.build(floor.PLANS[idx], transfer.plans(idx), work, ref)
    plan = case(idx)[1]
    if name == "parallel":
        plan = replace(plan, dy_tile="64x64x128_parallel")
    plans = {"nv": plan, "mx": study.case(idx)[2]}
    if name == "mx":
        return pub.build("mx", plans, work, ref, "adamw", False)

    def invoke(x, gu, down, route, plan, peaks, joint):
        return published_situ_experts(
            x, gu, down, route, peaks, schedule=plan, **selected
        )

    with patch.object(pub, "published", invoke):
        if name == "transplant":
            # Keep published weights and optimizer. Apply the previous E32
            # backward rewrites and GEMM schedules only during graph capture.
            def with_summaries(key, cfg, inputs, reference):
                assert key == "staged" and cfg == plans
                return pub.build("publish", cfg, inputs, reference, "adamw", False)

            with patch.object(floor.prior.base, "build", with_summaries):
                return floor.screen.build(floor.PLANS[idx], plans, work, ref)
        if name == "published":
            return pub.build("publish", plans, work, ref, "adamw", False)
        rewrite = TrainingSeeds(("routed",), share_gradient=False)
        with config.patch(
            post_grad_custom_pre_pass=rewrite,
            fx_graph_cache=False,
            fallback_random=False,
        ):
            run = pub.build("publish", plans, work, ref, "adamw", False)
        assert rewrite.counts["routed"] == 1, rewrite.counts
        print(rewrite.counts, flush=True)
        return run


def profile(args):
    root = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/published"
    rows = {
        r["index"]: r for r in json.loads((root / "search1.json").read_text())["rows"]
    }
    report = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "rows": [],
    }
    captures = {}
    for idx in args.ids:
        shape, plan = case(idx)
        row = rows[idx]
        assert row["schedule"] == asdict(plan) and row["shape"] == list(shape)
        work = pub.inputs(shape)
        initial = work[0][1:3]
        ref = pub.oracle(*work)
        runs = {
            name: build(idx, name, work, ref, row["selected"])
            for name in args.arms
            if idx == 0 or name != "parallel"
        }
        out = {
            "index": idx,
            "shape": shape,
            "selected": row["selected"],
            "timings_ms": {k: [] for k in runs},
            "checks": {},
            "equal_to_published": {},
        }
        if "transplant" in runs and "published" in runs:
            args0, ids, inv, dy = work
            mutable = (args0[0], ids, inv, dy)
            saved = [t.detach().clone() for t in mutable]
            pair = {"nv": runs["published"], "publish": runs["transplant"]}
            for run in pair.values():
                run.opt.restore(initial)
            pub.check(pair, work)
            out["exact_changed_updates"] = 3
            with torch.no_grad():
                for t, before in zip(mutable, saved, strict=True):
                    t.copy_(before)
            del saved, before
        for run in runs.values():
            run.opt.restore(initial)
            torch.manual_seed(811)
            run.replay()
        for name, run in runs.items():
            if name in ("seeded", "parallel", "transplant") and "published" in runs:
                out["equal_to_published"][name] = [
                    torch.equal(a, b)
                    for a, b in zip(runs["published"].values, run.values, strict=True)
                ]
                assert all(out["equal_to_published"][name])
            out["checks"][name] = run.checks
        for i in range(-4, 24 if not args.counters else 0):
            names = list(runs)
            offset = (i // 2) % len(names)
            order = names[offset:] + names[:offset]
            for name in order[::-1] if i % 2 else order:
                run = runs[name]
                run.opt.restore(initial)
                torch.manual_seed(1000 + i)
                sample = pub.clock(run, 8)
                if i >= 0:
                    out["timings_ms"][name].append(sample)
        for name, run in runs.items():
            run.opt.restore(initial)
            # CUDA graph replay needs live input storage even after the next shape builds.
            captures[f"e32_{idx}_{name}"] = (run, work)
        report["rows"].append(out)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.timing:
        return
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for label, (run, work) in captures.items():
        torch.manual_seed(811)
        with torch.cuda.nvtx.range(label):
            if args.counters:
                for graph in run.graphs[:2]:
                    graph.replay()
            else:
                print(label, pub.clock(run, 24), flush=True)
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    for run, _ in captures.values():
        assert all(t.isfinite().all() for t in run.values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", type=int, choices=(0, 5), default=[0, 5])
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("published", "seeded", "parallel", "prepared", "mx", "transplant"),
        default=["published", "seeded", "parallel", "prepared", "transplant", "mx"],
    )
    p.add_argument("--counters", action="store_true")
    p.add_argument("--timing", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        profile(args)
