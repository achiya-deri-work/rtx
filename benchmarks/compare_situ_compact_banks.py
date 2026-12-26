"""Run the seed-bank protocol with on-demand rounding in both NV arms."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_seed_banks as job
from .situ_compact_banks import use

PLANS = {0: (512, 16, False), 5: (1024, 8, False)}
pair = job.pair


def capture(idx, role, plan, args, ids, inv, dy, variant):
    torch.compiler.reset()
    mode = "mx" if role == "mx" else "nv"

    def layer(x, g, w, v):
        return job.moe.dynamic(mode, plan, x, g, w, (ids, v, inv))

    torch.manual_seed(321)
    rewrite = job.TrainingSeeds(
        ("routed",) if mode == "nv" else (), share_gradient=False
    )
    paired = role == "nv" and variant in ("dx", "dw")
    direct = variant in ("direct", "tile") and role == "nv"
    if direct:
        from .situ_slot_dy import DirectSeeds

        assert idx == 0
        rewrite = DirectSeeds(variant)
    early = variant == "early" and role == "nv"
    if early:
        from .situ_early_x import PLACEMENT, EarlySeeds

        rewrite = EarlySeeds()
    if (variant == "parallel" and role == "nv") or (
        variant == "early" and mode == "nv"
    ):
        assert idx == 0
        plan = replace(plan, dy_tile="64x64x128_parallel")
    if variant == "registered" and role == "nv":
        assert idx == 5
        plan = replace(plan, overlap_scan="compact_cta")
    tail = variant == "tail" and role == "nv"
    if variant == "tail" and mode == "nv":
        from .situ_dx_tail import SCHEDULE, TAILS, TailSeeds, base_plan

        plan = base_plan(idx, plan)
        if tail:
            rewrite = TailSeeds(True)
    if paired:
        from .situ_dynamic_pair import PairSeeds

        rewrite = PairSeeds(variant == "dx")
    with (
        config.patch(
            post_grad_custom_pre_pass=rewrite,
            fx_graph_cache=False,
            fallback_random=False,
        ),
        use(*PLANS[idx])
        if role == "nv"
        and variant not in ("registered", "direct", "tile", "parallel", "early", "tail")
        and (not paired or idx == 5)
        else nullcontext(),
    ):
        if early or tail:
            context = SCHEDULE if tail else PLACEMENT
            token = context.set(TAILS[idx] if tail else "hidden_64_256")
            try:
                graph = pair.capture(layer, args, dy)
            finally:
                context.reset(token)
        else:
            graph = pair.capture(layer, args, dy)
    if paired or direct or early or tail:
        assert rewrite.hits == 1
    if mode == "nv":
        assert rewrite.counts["routed"] == 1
    return graph, dict(rewrite.counts)


@torch.no_grad()
def change(shape, ids, inv, args, dy):
    e, c, k, _, _ = shape
    m = e * c // k
    # K distinct experts per token with equal capacity, permuted token order.
    perm = torch.randperm(m, device="cuda")
    index = torch.stack([perm.roll(c * i) for i in range(k)])
    ids.copy_(index.view(e, c))
    inv.copy_((index.argsort(1) + torch.arange(k, device="cuda")[:, None] * m).T)
    assert ((inv // c).sort(1).values.diff(dim=1) > 0).all()
    weights = torch.randn(m, k, device="cuda").softmax(-1)
    args[-1].flatten().scatter_(0, inv.flatten(), weights.flatten())
    for t in args[1:3]:
        t.normal_(std=0.03)
    args[0].normal_()
    dy.normal_()


def run(idx, reverse, variant):
    shape, nv, mx, record = job.moe.config(idx)
    args, ids, inv, dy = pair.inputs(shape)
    reference = pair.oracle(args, ids, inv, dy)
    arms, checks, counts = {}, {}, {}
    order = ("mx", "prior", "nv")[:: -1 if reverse else 1]
    for role in order:
        arms[role], counts[role] = capture(
            idx, role, mx if role == "mx" else nv, args, ids, inv, dy, variant
        )
        torch.manual_seed(321)
        checks[role] = pair.screen(arms[role], reference)
    assert counts["prior"] == counts["nv"]
    del reference
    job.exact(arms, args, dy)
    with torch.no_grad():
        torch.manual_seed(825)
        args[0].normal_()
        dy.normal_()
    results = {}
    telemetry = [job.perf.devices.observe()]
    for base in ("prior", "mx"):
        data = pair.measure(arms, (base, "nv")[:: -1 if reverse else 1], replays=24)
        ratios, speed = pair.speed(
            [
                [("mx" if name == base else "nv", *t) for name, *t in g]
                for g in data["groups"]
            ]
        )
        results[base] = {**data, "ratios": ratios, "speed": speed}
        print("SPEED", shape, base, speed, flush=True)
        telemetry.append(job.perf.devices.observe())
    change(shape, ids, inv, args, dy)
    job.exact(arms, args, dy)
    extra = {}
    if variant == "tail":
        from .situ_dx_tail import TAILS, base_plan

        extra = {"tail": TAILS[idx], "effective_nv": asdict(base_plan(idx, nv))}
    return {
        **extra,
        "shape": shape,
        "idx": idx,
        "plan": PLANS[idx] if variant == "compact" or idx == 5 else None,
        "variant": variant,
        "nv": asdict(nv),
        "mx": record["mx"],
        "board": job.perf.job.board(),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "counts": counts,
        "results": results,
        "checks": checks,
        "telemetry": telemetry,
        "exact": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("idx", type=int, choices=(0, 5), nargs="+")
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--variant",
        choices=(
            "compact",
            "dx",
            "dw",
            "registered",
            "direct",
            "tile",
            "parallel",
            "early",
            "tail",
        ),
        default="compact",
    )
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.idx:
            prefix = "layer" if a.variant == "compact" else a.variant
            path = a.directory / f"{prefix}{idx}-{int(a.reverse)}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(idx, a.reverse, a.variant)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
