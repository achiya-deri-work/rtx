"""Qualify corrected SiTU derivatives under both ordinary and zero-rich inputs."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule, _routed

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic
from .probe_situ_bank_table import whichtest


def run(idx, reverse=False, *, stream=False, bf16=False):
    shape, _, mx = whichtest(idx)
    prior = json.loads(Path("docs/nvfp4_goal/joint_scatter/jreg0.json").read_text())
    row = next(r for r in prior if r["shape"] == list(shape))
    if json.loads(json.dumps(mx.to_dict())) != row["mx"]:
        raise ValueError("Changed MXFP8 comparison")
    base = SiTUExpertSchedule(**row["nv"])
    if base.adjoint != "paired_wide":
        raise ValueError("Expected the paired wide control")
    if bf16 and not stream:
        raise ValueError("Select --stream for the BF16 boundary check")
    if stream and (idx in (0, 5) or bf16):
        # E32 has an existing paired_fma score. For BF16 isolate the
        # cache change on every shape against the otherwise identical plan.
        base = replace(base, adjoint="paired_fma")
    nv = replace(base, adjoint="paired_stream" if stream else "paired_fma")
    args, ids, inv, dy = inputs(shape)
    if bf16:
        dy = dy.bfloat16()
    graphs = {}
    for key, plan in (("mx", mx), ("base", base), ("nv", nv))[:: -1 if reverse else 1]:

        def layer(x, g, w, v, plan=plan, key=key):
            route = (ids, v, inv)
            if bf16 and key != "mx":
                return _routed(
                    x,
                    g,
                    w,
                    route,
                    schedule=plan,
                    route_gradient="hidden",
                    rotation_size=16,
                    square_weights=True,
                    graph_cast=True,
                ).bfloat16()
            out = dynamic("mx" if key == "mx" else "nv", plan, x, g, w, route)
            return out.bfloat16() if bf16 else out

        torch.compiler.reset()
        torch.manual_seed(321)
        graphs[key] = capture(layer, args, dy)

    result = {}
    for kind in ("ordinary",) if stream else ("ordinary", "zero_rows", "zero_weights"):
        for seed in (671, 672, 673):
            torch.manual_seed(seed)
            with torch.no_grad():
                for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                    t.normal_(std=std)
                if kind == "zero_rows":
                    dy[::5].zero_()
                if kind == "zero_weights":
                    args[1][:, ::7].zero_()
            for arm in ("base", "nv"):
                torch.manual_seed(seed)
                f, b, y, grads = graphs[arm]
                f.replay()
                b.replay()
                if arm == "base":
                    expected = (y, *grads, torch.cuda.get_rng_state())
                else:
                    for a, r in zip(
                        (y, *grads, torch.cuda.get_rng_state()), expected, strict=True
                    ):
                        if not torch.equal(a.view(torch.uint8), r.view(torch.uint8)):
                            raise AssertionError((idx, kind, seed))
        ref = oracle(args, ids, inv, dy)
        checks = {}
        for key, graph in graphs.items():
            torch.manual_seed(321)
            checks[key] = screen(graph, ref)
        comparisons = {}
        controls = ("base", "mx") if kind == "ordinary" else ("base",)
        for arm in reversed(controls) if reverse else controls:
            pair = measure({"mx": graphs[arm], "nv": graphs["nv"]}, ("mx", "nv"), 12)
            ratios, gain = speed(pair["groups"])
            comparisons[arm] = dict(pair, ratios=ratios, speedup=gain)
            print(idx, kind, arm, gain, flush=True)
        result[kind] = dict(checks=checks, **comparisons)
    primary = result.pop("ordinary")
    return dict(
        shape=shape,
        nv=row["nv"] | {"adjoint": nv.adjoint},
        control_adjoint=base.adjoint,
        boundary="bf16" if bf16 else "fp32",
        reverse=reverse,
        mx=row["mx"],
        checks=primary["checks"],
        incumbent=primary["base"],
        stress=result,
        **primary["mx"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Select a fresh output")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            rows.append(run(idx, a.reverse, stream=a.stream, bf16=a.bf16))
            a.out.write_text(json.dumps(rows, indent=2) + "\n")
