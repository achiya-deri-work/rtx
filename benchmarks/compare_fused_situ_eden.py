"""Matched compiled-training graphs for dense SiTU. No norms or optimizer."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import torch

from rtx._nvfp4_mlp_reference import situ
from rtx.experimental_ms_eden_mlp import forward_config, ms_eden_mlp
from rtx.experimental_situ_eden import DelayedSiTU, SiTUSchedule, situ_eden
from rtx.fp4_mlp import nvfp4_mlp

from .compare_situ_backward import ORDERS, capture, metrics


def measure(arms, labels, replays=1):
    result = []
    for i, order in enumerate(("AB" * 4, *ORDERS)):
        if i > 1:
            time.sleep(4)
        group = []
        for label in order:
            key = labels[0 if label == "A" else 1]
            f, b, _, _ = arms[key]
            # Keep the first replay after switching arms. Averaging a
            # consecutive batch measures how much that transition costs.
            events = [
                tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
                for _ in range(replays)
            ]
            for start, mid, end in events:
                start.record()
                f.replay()
                mid.record()
                b.replay()
                end.record()
            events[-1][-1].synchronize()
            group.append(
                (
                    key,
                    sum(a.elapsed_time(b) for a, b, _ in events) / replays,
                    sum(b.elapsed_time(c) for _, b, c in events) / replays,
                    sum(a.elapsed_time(c) for a, _, c in events) / replays,
                )
            )
        if i:
            result.append(group)
    ms = {
        key: [median(t[j] for g in result for t in g if t[0] == key) for j in (1, 2, 3)]
        for key in labels
    }
    print(ms, flush=True)
    return {"ms": ms, "groups": result, "replays_per_sample": replays}


def compare(
    m,
    d,
    h,
    *,
    ablate,
    search_dir=None,
    rounding_plan=None,
    backward=False,
    dy_cols=8,
    adjoint=False,
    bank=False,
    tuned=None,
    control=None,
    replays=1,
):
    torch.manual_seed(713)

    def rand(*shape, std=1.0):
        return torch.randn(shape, device="cuda").mul_(std).bfloat16()

    args = [
        t.requires_grad_()
        for t in (rand(m, d), rand(2 * h, d, std=0.02), rand(d, h, std=0.02))
    ]
    dy = rand(m, d, std=0.01)
    cfg = forward_config(h, four_over_six=True)
    legacy = SiTUSchedule(keep_derivative=False, row_restore=False)
    functions = {"fused": lambda *a: situ_eden(*a, square=True, schedule=legacy)}
    meta = {}
    if rounding_plan is not None:
        base = SiTUSchedule(**rounding_plan)
        wide = replace(base, wide_round=True)
        arms = {
            "base": capture(lambda *a: situ_eden(*a, schedule=base), args, dy),
            "wide": capture(lambda *a: situ_eden(*a, schedule=wide), args, dy),
        }
        for f, b, y, g in arms.values():
            f.replay()
            b.replay()
            assert all(torch.isfinite(t).all() for t in (y, *g))
        return {
            "shape": [m, d, h],
            "schedule": asdict(base),
            **measure(arms, ("base", "wide"), replays),
        }
    if backward:
        plan = SiTUSchedule(
            joint_round=True, batch_draws=True, xor_exchange=d != 1024, dy_cols=dy_cols
        )
        if tuned is not None:
            plan = SiTUSchedule(**tuned)
        if bank:
            plan = replace(plan, adjoint_path="wide_bank")
        if adjoint:
            old = plan
            plan = replace(plan, adjoint_path="strips" if m == 2048 else "wide")
        meta = {"schedule": asdict(plan)}
        functions = {
            "fused": lambda *a: situ_eden(*a, schedule=plan),
            "mx": lambda *a: nvfp4_mlp(*a, config=cfg),
        }
        if bank:
            old = replace(plan, adjoint_path="wide")
            functions = {
                "wide": lambda *a: situ_eden(*a, schedule=old),
                "fused": functions["fused"],
            }
        if adjoint:
            functions["previous"] = lambda *a: situ_eden(*a, schedule=old)
            if m != 2048:
                extra = replace(plan, adjoint_path="wide_max")
                functions["partial"] = lambda *a: situ_eden(*a, schedule=extra)
        if control is not None:
            previous = SiTUSchedule(**control)
            meta["control_schedule"] = asdict(previous)
            functions["previous"] = lambda *a: situ_eden(*a, schedule=previous)
        if adjoint or bank or control is not None:
            state = torch.cuda.get_rng_state()
            ref = None
            meta["matched_draws"] = {}
            for name, fn in functions.items():
                if name == "mx":
                    continue
                torch.cuda.set_rng_state(state)
                y = fn(*args)
                actual = (y, *torch.autograd.grad(y, args, dy))
                if ref is None:
                    ref = actual
                counts = [int((a != b).sum()) for a, b in zip(actual, ref, strict=True)]
                meta["matched_draws"][name] = counts
                if any(counts):
                    raise RuntimeError(f"Matched-draw differences in {name}: {counts}")
            torch.cuda.set_rng_state(state)
    elif search_dir is not None:
        from rtx.autotune.situ_eden import tune_situ_eden

        result = tune_situ_eden(*args, output_dir=search_dir, max_trials=9)
        plan = result.config
        meta = {
            "schedule": asdict(plan),
            "trials": result.evaluated_trials,
            "search_s": result.elapsed_s,
        }
        print(meta, flush=True)
        functions = {
            "fused": lambda *a: situ_eden(*a, schedule=plan),
            "original": lambda *a: situ_eden(*a, schedule=legacy),
            "mx": lambda *a: nvfp4_mlp(*a, config=cfg),
            "delayed": DelayedSiTU(*args, schedule=plan),
        }
        if plan != SiTUSchedule():
            functions["default"] = situ_eden
    elif ablate:
        functions["row"] = lambda *a: situ_eden(*a, square=False, schedule=legacy)
    else:
        functions["eden"] = lambda *a: ms_eden_mlp(*a, config=cfg)
        functions["mx"] = lambda *a: nvfp4_mlp(*a, config=cfg)
    arms = {key: capture(fn, args, dy) for key, fn in functions.items()}
    checks = []
    with torch.no_grad():
        for stress in (False, True):
            if stress:
                args[0][::32].mul_(12)
            x, gu, w = [t.float() for t in args]
            z, g, u = situ(*(x @ gu.T).chunk(2, 1), cfg)
            y = z @ w.T
            dz = dy.float() @ w
            dp = torch.cat((dz * g, dz * u), 1)
            ref = dp @ gu, dp.T @ x, dy.float().T @ z
            row = {"stress": stress}
            for name, (f, b, out, grads) in arms.items():
                f.replay()
                b.replay()
                assert all(torch.isfinite(t).all() for t in (out, *grads))
                row[name] = {
                    "out_rel_l2": float((out.float() - y).norm() / y.norm()),
                    **metrics(grads, ref),
                }
                if not stress and any(
                    row[name][key]["rel_l2"] > 0.5
                    for key in ("dx", "gate", "up", "down")
                ):
                    raise RuntimeError(f"Excess gradient error in {name}")
                # Reject broken gradient rotations even when norms look normal.
                for key in ("dx", "gate", "up", "down"):
                    if row[name][key]["cos"] < (0.55 if stress else 0.85):
                        raise RuntimeError(
                            f"Misaligned {name} gradient {key}: {row[name]}"
                        )
            checks.append(row)
        args[0].normal_()
    return {
        **meta,
        "shape": [m, d, h],
        "checks": checks,
        **{
            key: measure(arms, (key, "fused"), replays)
            for key in arms
            if key != "fused"
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ablate", action="store_true")
    group.add_argument(
        "--search-dir",
        type=Path,
        help="Run 1x16 training qualification with an RTX tuning cache",
    )
    group.add_argument(
        "--rounding",
        type=Path,
        help="Compare scale launches using schedules from a previous --search-dir JSON report",
    )
    group.add_argument(
        "--backward",
        action="store_true",
        help="Compare fused MS-EDEN and the MXFP8 control using the profiled panel schedules",
    )
    p.add_argument(
        "--long-dy",
        action="store_true",
        help="Run the two long-token backward cases with 32-column dY preparation",
    )
    p.add_argument(
        "--adjoint",
        action="store_true",
        help="Compare new SiTU adjoints, previous schedule and MXFP8 control",
    )
    p.add_argument("--bank", action="store_true", help="Compare VPL16 scratch layouts")
    p.add_argument(
        "--plans",
        type=Path,
        help="Replay measured schedules against MXFP8 using a shape/config JSON list",
    )
    p.add_argument(
        "--control-plans",
        type=Path,
        help="Also compare previous schedules with identical draws",
    )
    p.add_argument(
        "--replays",
        type=int,
        default=1,
        help="Consecutive fresh forward/backward pairs per sample",
    )
    opts = p.parse_args()
    if opts.replays < 1:
        p.error("--replays must be positive")
    if opts.control_plans and not opts.plans:
        p.error("--control-plans needs --plans")
    if opts.plans and (not opts.backward or opts.adjoint or opts.bank or opts.long_dy):
        p.error("--plans requires --backward alone")
    if opts.bank and (opts.adjoint or not opts.backward):
        p.error("--bank needs --backward without --adjoint")
    if opts.adjoint and not opts.backward:
        p.error("--adjoint needs --backward")
    if opts.long_dy and not opts.backward:
        p.error("--long-dy needs --backward")
    plans = {}
    if opts.rounding:
        plans = {
            tuple(case["shape"]): case["schedule"]
            for case in json.loads(opts.rounding.read_text())["cases"]
        }
    tuned = {}
    if opts.plans:
        tuned = {
            tuple(row["shape"]): row["config"]
            for row in json.loads(opts.plans.read_text())
        }
        if not tuned:
            p.error("Empty schedule list")
    controls = {}
    if opts.control_plans:
        controls = {
            tuple(row["shape"]): row["config"]
            for row in json.loads(opts.control_plans.read_text())
        }
        if not tuned.keys() <= controls.keys():
            p.error("Missing control schedule")
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cases": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        shapes = [(8192, 768, 1536), (2048, 768, 256), (8192, 1024, 2560)]
        if plans or tuned:
            shapes = list(plans or tuned)
        elif opts.search_dir is not None or opts.backward:
            shapes.append((4096, 512, 1280))
        if opts.adjoint or opts.bank:
            shapes.sort()
        if opts.bank:
            shapes = [s for s in shapes if s[0] > 2048]
        if opts.long_dy:
            shapes = [shape for shape in shapes if shape[0] == 8192]
        for dims in shapes:
            torch.compiler.reset()
            print(dims, flush=True)
            report["cases"].append(
                compare(
                    *dims,
                    ablate=opts.ablate,
                    search_dir=opts.search_dir,
                    rounding_plan=plans.get(dims),
                    backward=opts.backward,
                    dy_cols=32
                    if opts.long_dy or ((opts.adjoint or opts.bank) and dims[0] == 8192)
                    else 8,
                    adjoint=opts.adjoint,
                    bank=opts.bank,
                    tuned=tuned.get(dims),
                    control=controls.get(dims),
                    replays=opts.replays,
                )
            )
            opts.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
