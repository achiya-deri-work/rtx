"""Matched raw packed training comparison per case. Use a fresh process for each row."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

import rtx
from benchmarks.bench_rtx_fa4 import Case, backend_api, input_data, oracle
from benchmarks.review_training_paths import capture, pair
from benchmarks.study_cute_panels import CASES
from rtx.autotune import tune_mxfp8_flash_attention as tune

img = tuple(CASES["images"])
cases = {
    "tiny": (4, 4, 64, False, (512,) * 16, None),
    "vit": (12, 12, 64, False, img, None),
    "large": (16, 16, 64, False, (1024,) * 16, None),
    "xl": (24, 24, 64, False, img, None),
    "gqa": (16, 4, 128, True, (2048,) * 4, None),
    "llm": (32, 8, 128, True, (4096,) * 2, None),
    "cross": (
        12,
        12,
        64,
        False,
        (256, 512, 256, 512, 128, 384, 384, 512),
        (1024, 2048, 3840, 4096, 576, 1024, 1536, 2048),
    ),
}


def run(args):
    name = args.case
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    h, hk, d, causal, qs, ks = cases[name]
    case = Case(True, qs, ks or qs, h, hk, d, causal)
    x, dy, kw = input_data(case, 87)
    opts = {k: v for k, v in kw.items() if k != "scale"}
    # Rotate the ragged packs during tuning, then time their original order.
    profiles = [(qs[::-1], ks[::-1])] if ks else [qs[::-1], qs[3:] + qs[:3]]
    cache = out / ("widecache-" + name)
    if cache.exists():
        raise FileExistsError("Use a fresh output directory to measure first-hit tuning.")

    def calibrate(policy, only=False):
        return tune(
            *x,
            **opts,
            workload_samples=profiles,
            autotune_cache_dir=cache,
            tuning_policy=policy,
            cache_only=only,
        )

    start = time.monotonic()
    base = calibrate(None, True)
    win = calibrate(None)
    seconds = time.monotonic() - start
    assert win == calibrate(None, True)
    report = {
        "case": asdict(case),
        "torch": torch.__version__,
        "quick": win.schedule,
        "seed": base.schedule,
        "seconds": seconds,
    }
    refined = win
    if name in ("vit", "gqa", "cross"):
        t = time.monotonic()
        refine = calibrate(
            rtx.AutotunePolicy.preset("quick", max_trials=12, cache_behavior="refine", max_seconds=90)
        )
        report.update(refined=refine.schedule, refine_s=time.monotonic() - t)
        refined = refine
    print(report, flush=True)

    def mx(plan):
        return capture(lambda: rtx.mxfp8_flash_attention(*x, **kw, plan=plan), x, dy)

    b = mx(win)
    ref = oracle(case, x, dy)

    def errors(arm):
        return [float((a.float() - v).norm() / v.norm()) for a, v in zip(arm[1], ref, strict=True)]

    report["fp32_l2"] = errors(b)
    print("fp32", report["fp32_l2"], flush=True)
    assert all(
        math.isfinite(v) and v < lim
        for v, lim in zip(report["fp32_l2"], (0.08, 0.12, 0.12, 0.12), strict=True)
    )
    for key, plan in [("default", base), ("refine", refined)]:
        if plan == win:
            report[key] = None
        elif key == "refine" and plan == base:
            report[key] = "default"
        else:
            a = mx(plan)
            report[key] = pair(a, b, {"case": name + "-" + key})
            del a
    for key in ("fa2", "fa4"):
        fn, meta = backend_api(key, args)
        a = capture(lambda fn=fn: fn(*x, **kw), x, dy)
        report[key] = pair(a, b, {"case": name + "-" + key, "fp32": errors(a), "pin": meta.get("pin")})
        del a
    (out / ("wide-" + name + ".json")).write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fa4-source", required=True, type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
