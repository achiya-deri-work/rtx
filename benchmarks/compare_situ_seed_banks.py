"""Revisit dynamic H128 banks with the compiled SiTU seed rewrite."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_mx as pair
from . import compare_situ_one_pass as moe
from .compare_d512_native import exact, perf
from .situ_partner_rng import TrainingSeeds


def run(idx, reverse, dest):
    shape, nv, mx, record = moe.config(idx)
    args, ids, inv, dy = pair.inputs(shape)
    reference = pair.oracle(args, ids, inv, dy)
    arms, checks = {}, {}
    order = ("mx", "prior", "nv")[:: -1 if reverse else 1]
    for key in order:
        torch.compiler.reset()
        mode = "mx" if key == "mx" else "nv"
        plan = mx if key == "mx" else nv

        def layer(x, g, w, v, mode=mode, plan=plan):
            return moe.dynamic(mode, plan, x, g, w, (ids, v, inv))

        torch.manual_seed(321)
        rewrite = TrainingSeeds(
            ("routed",) if key == "nv" else (), share_gradient=False
        )
        with config.patch(
            post_grad_custom_pre_pass=rewrite,
            fx_graph_cache=False,
            fallback_random=False,
        ):
            arms[key] = pair.capture(layer, args, dy)
        if key == "nv":
            counts = dict(rewrite.counts)
            if counts.get("routed") != 1:
                raise ValueError(("Unmatched bank", shape, counts))
        torch.manual_seed(321)
        checks[key] = pair.screen(arms[key], reference)
    del reference
    exact(arms, args, dy)
    with torch.no_grad():
        torch.manual_seed(825)
        args[0].normal_()
        dy.normal_()
    results = {}
    telemetry = [perf.devices.observe()]
    for base in ("prior", "mx"):
        data = pair.measure(arms, (base, "nv")[:: -1 if reverse else 1], replays=24)
        ratios, speed = pair.speed(
            [
                [("mx" if label == base else "nv", *t) for label, *t in g]
                for g in data["groups"]
            ]
        )
        results[base] = {**data, "ratios": ratios, "speed": speed}
        print("SPEED", shape, base, speed, flush=True)
        telemetry.append(perf.devices.observe())
    with torch.no_grad():
        e, c, k, _, _ = shape
        m = e * c // k
        new = torch.stack([torch.randperm(m, device="cuda") for _ in range(k)])
        ids.copy_(new.view(e, c))
        inv.copy_((new.argsort(1) + torch.arange(k, device="cuda")[:, None] * m).T)
        weights = torch.randn(m, k, device="cuda").softmax(-1)
        args[-1].flatten().scatter_(0, inv.flatten(), weights.flatten())
    exact(arms, args, dy)
    with dest.open("x") as f:
        json.dump(
            {
                "shape": shape,
                "idx": idx,
                "nv": asdict(nv),
                "mx": record["mx"],
                "board": perf.job.board(),
                "torch": str(torch.__version__),
                "reverse": reverse,
                "counts": counts,
                "results": results,
                "checks": checks,
                "telemetry": telemetry,
                "exact": True,
            },
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("idx", type=int, choices=(0, 5), nargs="+")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.idx:
            path = a.directory / f"bank{idx}-{int(a.reverse)}.json"
            if path.exists():
                raise FileExistsError(path)
            run(idx, a.reverse, path)
