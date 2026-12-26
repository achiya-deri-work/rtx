"""Try smaller down or input-gradient panels to reduce expanded H128 expert traffic."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .profile_situ_h128_batch import (
    SiTUExpertSchedule,
    check,
    dynamic,
    load,
    pair,
    published_situ_experts,
    settings,
    summaries,
)


def run(r, dx=False):
    e, _, _, d, _ = r["bank"]
    check(r, e, r["tokens"], panel=128 if dx else None)
    assert str(torch.cuda.get_device_properties(0).uuid) == r["device"]
    assert str(torch.__version__) == r["torch"]
    data = pair.inputs(r["bank"])
    args, ids, inv, dy = data
    ref = pair.oracle(*data)
    peaks = summaries(args[1:3])
    mx = pair.mx_experts(r["mx_variant"], ids.shape[1])
    initial = SiTUExpertSchedule(**r["nv"])
    results = {}
    graphs = {}

    def make(width):
        def fn(x, g, w, v):
            return published_situ_experts(
                x, g, w, (ids, v, inv), peaks, schedule=plan, reverse=e == 128
            )

        plan = (
            replace(initial, dx_panel=width)
            if dx
            else replace(initial, down_panel=width)
        )
        return fn

    def control(x, g, w, v):
        return dynamic("mx", mx, x, g, w, (ids, v, inv))

    widths = (
        (initial.dx_panel, 128, 256, d // 2)
        if dx
        else (initial.down_panel, 128, 256, d)
    )
    for w in (*widths, "mx"):
        torch.compiler.reset()
        torch.manual_seed(321)
        g = pair.capture(control if w == "mx" else make(w), args, dy)
        torch.manual_seed(321)
        ms, scores = pair.screen(g, ref)
        if w not in (widths[0], "mx"):
            torch.testing.assert_close(g[2:], graphs[widths[0]][2:], atol=0, rtol=0)
        results[w] = {"ms": ms, "checks": scores}
        graphs[w] = g
        print(w, ms, flush=True)
    best = min(widths, key=lambda w: results[w]["ms"][2 if dx else 0])
    labels = ("mx", "nv") if e == 128 else ("nv", "mx")
    held = pair.measure({"nv": graphs[best], "mx": graphs["mx"]}, labels, 12)
    ratios, speed = pair.speed(held["groups"])
    worst = list(map(min, zip(*ratios, strict=True)))
    print("panel", best, speed, worst, flush=True)
    return {
        "bank": r["bank"],
        "torch": r["torch"],
        "device": r["device"],
        "nv": r["nv"],
        "axis": "dx" if dx else "down",
        "screen": results,
        "winner": best,
        "routed": {
            "speed": speed,
            "worst": worst,
            "checks": {"mx": results["mx"]["checks"], "nv": results[best]["checks"]},
            **held,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--dx",
        action="store_true",
        help="Screen dX widths by joint forward and backward time",
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(load(a.source), a.dx)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")
