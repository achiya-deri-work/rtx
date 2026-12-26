"""Try one mixed CTA grid for both H128 banks at fixed outer scale.

This probe changes the weight policy relative to dynamic training. Check
against the existing fixed-weight implementation under the same draws.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from rtx.experimental_situ_eden import _peaks
from rtx.experimental_situ_moe import (
    SiTUExpertSchedule,
    _overlap_square,
    _square_weights,
    situ_eden_routed_experts,
)

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic, schedules


def verify(data, dx, panel):
    x, g, w = (t.detach() for t in data[:3])
    e = g.shape[0]
    fresh = [torch.empty_like(v) for v in (x, g, w)]
    x, g, w = fresh
    for std in (0.0, 1e-6, 0.02, 0.5, 5.0):
        for t in fresh:
            t.normal_(std=std)
        r, _, f = _peaks(x, g.flatten(0, 1), w.flatten(0, 1), 0.5, True, e, True)
        ref = [
            r,
            f,
            *_square_weights(g.flatten(0, 1), f[1:2], e, True, True, dx),
            *_square_weights(w.flatten(0, 1), f[3:], e, False, True, panel),
        ]
        for first, late in ((True, True), (False, False)):
            tensors = _overlap_square(x, g, w, dx, panel, first, late, 2048, True, True)
            for i, (a, b) in enumerate(zip(tensors, ref, strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(("Packed mismatch", std, i))
    print("Matched fixed outer factors and all bytes", flush=True)


def profile(idx, full):
    shape, plans = schedules(idx, wide=True)
    row = next(
        r
        for r in json.loads(Path("docs/nvfp4_goal/overlap/or0.json").read_text())
        if r["shape"] == list(shape)
    )
    plan = SiTUExpertSchedule(**row["nv"])
    fixed_plan = replace(plan, overlap_scan="")
    if json.loads(json.dumps(plans["mx"].to_dict())) != row["mx"]:
        raise ValueError("MXFP8 schedule changed")
    args, ids, inv, dy = inputs(shape)
    verify(args, plan.dx_panel or 0, plan.down_panel)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    checks = {}
    for key in ("mx", "dynamic", "fixed", "joint"):

        def layer(x, g, w, v, key=key):
            route = (ids, v, inv)
            if key == "mx":
                return dynamic("mx", plans["mx"], x, g, w, route)
            if key in ("fixed", "joint"):
                return situ_eden_routed_experts(
                    x,
                    g,
                    w,
                    route,
                    schedule=fixed_plan if key == "fixed" else plan,
                    rotation_size=16,
                    square_weights=True,
                    route_gradient="hidden",
                    fixed_weight_scale=True,
                )
            return dynamic("nv", plan, x, g, w, route)

        torch.compiler.reset()
        graphs[key] = capture(layer, args, dy)
    for key in [*graphs, *reversed(graphs)]:
        torch.manual_seed(321)
        checks.setdefault(key, []).append(screen(graphs[key], ref))
    for seed in (671, 672, 673):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        for key in ("fixed", "joint"):
            torch.manual_seed(seed)
            f, b, y, grads = graphs[key]
            f.replay()
            b.replay()
            if key == "fixed":
                state = torch.cuda.get_rng_state()
            else:
                if not torch.equal(state, torch.cuda.get_rng_state()):
                    raise ValueError("RNG change")
                torch.testing.assert_close(
                    (y, grads), graphs["fixed"][2:], rtol=0, atol=0
                )
    out = {
        "shape": shape,
        "plan": asdict(plan),
        "mx": row["mx"],
        "checks": checks,
        "implementation": "registered",
    }
    print(
        idx,
        {k: [round(v * 1000, 2) for v in c[1][0]] for k, c in checks.items()},
        flush=True,
    )
    if full:
        for k in ("fixed", "mx"):
            group = measure({"mx": graphs[k], "nv": graphs["joint"]}, ("mx", "nv"), 12)
            ratios, gain = speed(group["groups"])
            out[k + "_comparison"] = dict(ratios=ratios, speedup=gain, **group)
            print(idx, k, gain, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=[0, 1, 3, 5, 6])
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh path")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for idx in a.indices:
            rows.append(profile(idx, a.full))
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
