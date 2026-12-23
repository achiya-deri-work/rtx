"""Measure fresh-process packed expert reuse against the exact same warmed plans.

Start with a new profile_tuning_startup run on moe512-skew, expert cache off.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from . import tuning_regression as panel
from .profile_tuning_startup import Trace, _targets


def worker(root, effort, dest, phase, case="moe512-skew"):
    from rtx.kernels import _expert_cache as cache

    spec = panel.panel(0)[case]
    record = panel.cold_record(case, spec, root, effort, panel.metadata())
    winners = root / effort / record["cache"]
    os.environ["RTX_AUTOTUNE_CACHE_DIR"] = str(winners)
    before = panel.observe()
    trace = Trace()
    with torch.cuda.stream(torch.cuda.Stream()):
        with trace.watch(_targets()):
            (block, x, tables, dy, plan), actual = panel.suite.warm(
                spec, winners, "mxfp8", panel.suite.effort(effort)
            )
        ids = {k: w["id"] for k, w in actual.items()}
        if (
            ids != json.loads((root / "reload.json").read_text())["winners"]
            or plan.index != record["plan"]
        ):
            raise RuntimeError("installed plan changed")
        report = trace.report()
        report.update(winners=ids, objects=dict(cache._stats), before=before)
        print(phase, report["prepare_ns"] / 1e9, report["objects"], flush=True)
        if phase == "export" and not cache._stats["exports"]:
            raise RuntimeError("no objects exported")
        if phase == "reuse" and (not cache._stats["hits"] or cache._stats["builds"]):
            raise RuntimeError("incomplete object reuse")
        start = time.monotonic()
        graph, values, step = panel.suite.capture(block, x, tables, dy, True)
        torch.cuda.synchronize()
        report["capture_s"] = time.monotonic() - start
        checks = []
        for seed in (810, 811):
            gen = torch.Generator(device="cuda").manual_seed(seed)
            with torch.no_grad():
                x.normal_(generator=gen)
                dy.normal_(generator=gen)
            expected = step()
            graph.replay()
            replay = panel.suite.compare(expected, values)
            path = dest / f"reference-{seed}.pt"
            if phase == "control":
                torch.save([t.detach().cpu() for t in values], path)
            ref = torch.load(path, weights_only=True, map_location="cuda")
            errors = panel.suite.compare(ref, values)
            if max(*errors, *replay) > 0.01:
                raise RuntimeError(f"compiled reference mismatch {errors} {replay}")
            from rtx.autotune.attention_plans import _errors

            per_tensor = _errors(ref, values, 0.01)
            fresh = _errors(expected, values, 0.01)
            if per_tensor is None or fresh is None:
                raise RuntimeError("per-tensor output or gradient mismatch")
            checks.append(
                {
                    "relative_l2": errors,
                    "replay": replay,
                    "max_relative_l2": max(per_tensor),
                    "max_replay": max(fresh),
                }
            )
        report["checks"] = checks
        start_event, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start_event.record()
        for _ in range(64):
            graph.replay()
        end.record()
        end.synchronize()
        report["replay_ms"] = start_event.elapsed_time(end) / 64
        # Some factories run only during compiled graph preparation.
        report["prepare_objects"] = report["objects"]
        report["objects"] = dict(cache._stats)
        if phase == "export" and cache._stats["builds"] != cache._stats["exports"]:
            raise RuntimeError("incomplete object export")
        if phase == "reuse":
            exported = json.loads((dest / "export.json").read_text())["objects"]
            if cache._stats["builds"] or cache._stats["hits"] != exported[
                "exports"
            ] + exported.get("hits", 0):
                raise RuntimeError(f"factory mismatch {exported} -> {cache._stats}")
    report["after"] = panel.observe()
    panel.write(dest / f"{phase}.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--effort", choices=panel.EFFORTS, default="quick")
    parser.add_argument("--case", choices=panel.panel(0), default="moe512-skew")
    parser.add_argument("--all-static", action="store_true")
    phases = ("control", "export", "reuse", "repeat")
    parser.add_argument("--worker", choices=phases, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, dest = args.root.resolve(), args.output.resolve()
    if args.worker:
        worker(root, args.effort, dest, args.worker, args.case)
        return
    dest.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for var in (
        "TORCHINDUCTOR_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "RTX_MXFP8_CUTE_CACHE_DIR",
    ):
        env[var] = str(root / var)
    env.pop("RTX_EXPERT_CUTE_CACHE_DIR", None)
    env.pop("RTX_CUTE_OBJECT_CACHE_DIR", None)
    key = (
        "RTX_CUTE_OBJECT_CACHE_DIR" if args.all_static else "RTX_EXPERT_CUTE_CACHE_DIR"
    )
    for phase in phases:
        if phase in ("export", "reuse"):
            env[key] = str(dest / "objects")
        else:
            env.pop(key, None)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.expert_executable_reuse",
                str(root),
                str(dest),
                "--effort",
                args.effort,
                "--worker",
                phase,
                "--case",
                args.case,
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
