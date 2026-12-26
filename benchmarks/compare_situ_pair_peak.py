"""Pair dynamic routed H128 training graphs against scalar scans and full MXFP8."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_seed_banks as job
from .probe_situ_pair_peak import COMBINED, case, use


def capture(key, variant, plan, work):
    args, ids, inv, dy = work
    torch.compiler.reset()
    mode = "mx" if key == "mx" else "nv"

    def layer(x, g, w, v):
        return job.moe.dynamic(mode, plan, x, g, w, (ids, v, inv))

    rewrite = job.TrainingSeeds(
        ("routed",) if mode == "nv" else (), share_gradient=False
    )
    selected = variant if key == "nv" else "base"
    if selected in COMBINED and (
        not plan.joint_scatter or plan.overlap_scan == "compact_cta"
    ):
        raise ValueError("Expected joint scatter without compact_cta")
    torch.manual_seed(714)
    with (
        use(selected),
        config.patch(
            post_grad_custom_pre_pass=rewrite,
            fx_graph_cache=False,
            fallback_random=False,
        ),
    ):
        graph = job.pair.capture(layer, args, dy)
    if mode == "nv" and rewrite.counts.get("routed") != 1:
        raise AssertionError(rewrite.counts)
    return graph


def run(idx, variant, reverse, *, candidate=None, control=None):
    shape, nv, mx = case(idx)
    if control is not None:
        nv = control
    work = job.pair.inputs(shape)
    args, ids, inv, dy = work
    reference = job.pair.oracle(*work)
    arms = {}
    checks = {}
    for key in ("mx", "prior", "nv")[:: -1 if reverse else 1]:
        plan = mx if key == "mx" else nv
        if key == "nv" and candidate is not None:
            plan = candidate
        arms[key] = capture(key, variant, plan, work)
        torch.manual_seed(314)
        checks[key] = job.pair.screen(arms[key], reference)
    del reference
    job.exact(arms, args, dy)
    with torch.no_grad():
        torch.manual_seed(876)
        e, c, k, _, _ = shape
        n = e * c // k
        new = torch.stack([torch.randperm(n, device="cuda") for _ in range(k)])
        ids.copy_(new.view_as(ids))
        inv.copy_((new.argsort(1) + torch.arange(k, device="cuda")[:, None] * n).T)
        for t in args[1:3]:
            t.normal_(std=0.015)
        weights = torch.randn(n, k, device="cuda").softmax(-1)
        args[-1].flatten().scatter_(0, inv.flatten(), weights.flatten())
    job.exact(arms, args, dy)
    with torch.no_grad():
        args[0].normal_()
        dy.normal_(std=0.01)
    results = {}
    for base in ("prior", "mx")[:: -1 if reverse else 1]:
        data = job.pair.measure(arms, (base, "nv")[:: -1 if reverse else 1], replays=16)
        ratios, speed = job.pair.speed(
            [
                [("mx" if key == base else "nv", *times) for key, *times in group]
                for group in data["groups"]
            ]
        )
        results[base] = {**data, "ratios": ratios, "speed": speed}
        print(shape, variant, base, speed, flush=True)
    job.exact(arms, args, dy)
    return {
        "shape": shape,
        "nv": asdict(candidate if candidate is not None else nv),
        **({"prior": asdict(nv)} if candidate is not None else {}),
        "mx": mx.to_dict(),
        "checks": checks,
        "pairs": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--variant", choices=("pair", "int", *COMBINED), default="pair")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    doc = {
        "device": torch.cuda.get_device_name(0),
        "weight_preparation": "fresh_square_in_forward",
        "optimizer_included": False,
        "torch": str(torch.__version__),
        "reverse": a.reverse,
        "variant": a.variant,
        "cases": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            doc["cases"].append(run(i, a.variant, a.reverse))
            a.dest.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
