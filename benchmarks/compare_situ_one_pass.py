"""Whole H128 training graphs with weight packing, scatter and reduction."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx import experimental_situ_moe as moe

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic
from .probe_situ_bank_table import whichtest
from .situ_one_pass import replace_pack


def config(idx):
    shape, _, mx = whichtest(idx)
    path = {3: "retention/evreg0", 5: "paired_fma/adj0"}.get(idx, "last_use/streamreg0")
    rows = json.loads(Path(f"docs/nvfp4_goal/{path}.json").read_text())
    row = next(r for r in rows if r["shape"] == list(shape))
    if row["mx"] != json.loads(json.dumps(mx.to_dict())):
        raise ValueError("Changed MXFP8 control")
    return shape, moe.SiTUExpertSchedule(**row["nv"]), mx, row


def build(idx, tag):
    _shape, base, mx, _ = config(idx)
    ctx = nullcontext()
    if tag == "fixed":
        plan = replace(base, overlap_scan="gate", joint_scatter=False)
    elif tag not in ("mx", "nv"):
        order = tag.removesuffix("_stream")
        plan = replace(base, joint_scatter=True)
        ctx = patch.object(
            moe,
            "_overlap_square",
            partial(replace_pack, order=order, stream=tag.endswith("_stream")),
        )
    else:
        plan = mx if tag == "mx" else base

    def forward(x, g, w, route):
        if tag == "fixed":
            return moe.situ_eden_routed_experts(
                x,
                g,
                w,
                route,
                schedule=plan,
                rotation_size=16,
                square_weights=True,
                route_gradient="hidden",
                fixed_weight_scale=True,
            )
        return dynamic("mx" if tag == "mx" else "nv", plan, x, g, w, route)

    return forward, ctx


def run(idx, reverse, confirm):
    shape, _, _, row = config(idx)
    args, ids, inv, dy = inputs(shape)
    names = (
        ["mx", "nv", "fixed", confirm]
        if confirm
        else ["mx", "nv", "fixed", "mixed", "first", "last", "mixed_stream"]
    )
    graphs = {}
    ref = oracle(args, ids, inv, dy)
    for tag in names[::-1] if reverse else names:
        forward, ctx = build(idx, tag)

        def layer(x, g, w, v, fn=forward):
            return fn(x, g, w, (ids, v, inv))

        torch.compiler.reset()
        with ctx:
            torch.manual_seed(712)
            graphs[tag] = capture(layer, args, dy)
    rows = {key: {"us": [], "errors": []} for key in names}
    for tag in [*graphs, *reversed(graphs)]:
        torch.manual_seed(715)
        t, _metrics = screen(graphs[tag], ref)
        rows[tag]["us"].append([1000 * u for u in t])
    for seed in (724, 725, 726):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        ref = oracle(args, ids, inv, dy)
        for tag in names:
            torch.manual_seed(seed)
            f, b, y, grads = graphs[tag]
            f.replay()
            b.replay()
            state = torch.cuda.get_rng_state()
            if tag == "nv":
                rng = state
            elif tag != "mx":
                assert torch.equal(state, rng)
            outputs = (y, *grads)
            if tag == "mixed":
                ordinary = outputs
            if not confirm and tag in ("first", "last", "mixed_stream"):
                torch.testing.assert_close(ordinary, outputs, atol=0, rtol=0)
            errors = [
                ((a.float() - r).norm() / r.norm()).item()
                for a, r in zip(outputs, ref, strict=True)
            ]
            assert all(0 <= v < 0.6 for v in errors)
            rows[tag]["errors"].append(errors)
    for tag, v in rows.items():
        print(
            idx,
            tag,
            *[
                [round(median(col), 4) for col in zip(*v[key], strict=True)]
                for key in ("us", "errors")
            ],
            flush=True,
        )
    pairs = {}
    if confirm:
        for arm in ("mx", "nv") if reverse else ("nv", "mx"):
            result = measure(
                {"mx": graphs[arm], "nv": graphs[confirm]}, ("mx", "nv"), 12
            )
            ratios, gain = speed(result["groups"])
            pairs[arm] = dict(**result, ratios=ratios, speedup=gain)
            print("pair", idx, arm, gain, flush=True)
    return {
        "shape": shape,
        "mx": row["mx"],
        "nv": row["nv"],
        "reverse": reverse,
        "rows": rows,
        "confirm": confirm,
        "pairs": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--confirm", choices=("mixed", "first", "last", "mixed_stream"))
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    rows_out = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            rows_out.append(run(i, a.reverse, a.confirm))
            a.dest.write_text(json.dumps(rows_out, indent=2, allow_nan=False) + "\n")
