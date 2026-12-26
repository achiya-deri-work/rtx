"""Replay schedules chosen by the two first-hit policies under fullgraph compilation."""

import argparse
import json
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule, _routed

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic, schedules


def compare(idx, root, module_dy=False):
    shape, plans = schedules(idx, wide=True)
    work = inputs(shape)
    args, ids, inv, dy = work
    if module_dy:
        dy = dy.bfloat16()
    ref = oracle(args, ids, inv, dy.float())
    if module_dy:
        ref = (ref[0].bfloat16(), *ref[1:])
    graphs = {}
    results = {}
    for key, filename in (
        ("before", "partner_reseed" if module_dy else "partner_first"),
        ("after", "dy_first" if module_dy else "partner_reseed"),
        ("mx", None),
    ):
        if filename:
            rows = json.loads((root / (filename + ".json")).read_text())
            config = next(r["config"] for r in rows if tuple(r["shape"]) == shape)
            plan = SiTUExpertSchedule(**config)
        else:
            plan = plans["mx"]
            config = plan.to_dict()

        def fn(x, g, w, v, plan=plan, key=key):
            if module_dy and key != "mx":
                return _routed(
                    x,
                    g,
                    w,
                    (ids, v, inv),
                    schedule=plan,
                    rotation_size=16,
                    square_weights=True,
                    route_gradient="hidden",
                    graph_cast=True,
                ).bfloat16()
            y = dynamic("mx" if key == "mx" else "nv", plan, x, g, w, (ids, v, inv))
            return y.bfloat16() if module_dy else y

        torch.compiler.reset()
        graphs[key] = capture(fn, args, dy)
        ms, scores = screen(graphs[key], ref)
        results[key] = {"config": config, "ms": ms, "checks": scores}
        print(idx, key, ms, flush=True)
    errors = []
    for seed in (748, 749, 750):
        torch.manual_seed(seed)
        with torch.no_grad():
            args[0].normal_()
            args[1].normal_(std=0.02)
            args[2].normal_(std=0.02)
            dy.normal_(std=0.01)
            ids.add_(1).remainder_(len(args[0]))
            inv.copy_(inv.roll(1, 0))
        for key in ("before", "after"):
            torch.manual_seed(seed)
            f, b, y, grads = graphs[key]
            f.replay()
            b.replay()
            if key == "before":
                state = torch.cuda.get_rng_state()
                expected = (y, *grads)
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                err = [
                    float(
                        (a.detach().float() - r.detach().float()).norm()
                        / r.detach().float().norm().clamp_min(1e-20)
                    )
                    for a, r in zip((y, *grads), expected, strict=True)
                ]
                if (
                    not all(v <= 0.005 for v in err)
                    or not torch.equal(y, expected[0])
                    or not torch.equal(grads[-1], expected[-1])
                ):
                    raise ValueError(err)
                errors.append(err)
    pairs = {}
    for name in ("before", "mx"):
        pair = measure({"mx": graphs[name], "nv": graphs["after"]}, ("mx", "nv"), 12)
        ratios, gain = speed(pair["groups"])
        if name == "before":
            pair["ms"] = {"before": pair["ms"]["mx"], "after": pair["ms"]["nv"]}
            pair["groups"] = [
                [["before" if tag == "mx" else "after", *v] for tag, *v in g]
                for g in pair["groups"]
            ]
        print(idx, name, gain, flush=True)
        pairs[name] = dict(pair, ratios=ratios, speedup=gain)
    return dict(
        shape=shape,
        schedules=results,
        relative_l2=errors,
        before=pairs["before"],
        **pairs["mx"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--root", type=Path, default=Path("docs/nvfp4_goal/partner_tiles"))
    p.add_argument(
        "--module-dy",
        action="store_true",
        help="Use BF16 boundaries and compare the two dY search policies",
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    data = {"rows": [], "module_dy": a.module_dy}
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            data["rows"].append(compare(idx, a.root, a.module_dy))
            a.out.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
