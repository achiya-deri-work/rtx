"""Paired fullgraph H128 expert training with 64-channel scratch and published scales."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule
from rtx.experimental_situ_step import published_situ_experts

from . import compare_situ_mx as pair
from .compare_situ_publish import summaries
from .compare_situ_published_model import settings
from .compare_situ_step import dynamic
from .report_situ_h128_dx import ROOT, load


def run(ref):
    args, ids, inv, dy = pair.inputs(ref["bank"])
    oracle = pair.oracle(args, ids, inv, dy)
    peaks = summaries(args[1:3])
    mx = pair.mx_experts(ref["mx_variant"], ids.shape[1])
    old = SiTUExpertSchedule(**ref["nv"])
    plan = replace(old, half_panel=True, wide_down=False, dx_k128=False)
    reverse = ref["experts"] == 128

    def fp4(x, g, w, v):
        return published_situ_experts(
            x, g, w, (ids, v, inv), peaks, schedule=plan, reverse=reverse
        )

    def fp8(x, g, w, v):
        return dynamic("mx", mx, x, g, w, (ids, v, inv))

    def original(x, g, w, v):
        return published_situ_experts(
            x, g, w, (ids, v, inv), peaks, schedule=old, reverse=reverse
        )

    labels = ("mx", "nv") if reverse else ("nv", "mx")
    arms, checks = {}, {}
    for name, op in (("control", original), ("nv", fp4), ("mx", fp8)):
        torch.compiler.reset()
        torch.manual_seed(321)
        arms[name] = pair.capture(op, args, dy)
        torch.manual_seed(321)
        checks[name] = pair.screen(arms[name], oracle)[1]
    for seed in (321, 322, 323):
        for name in ("control", "nv"):
            torch.manual_seed(seed)
            f, b, y, grads = arms[name]
            f.replay()
            b.replay()
            if name == "control":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
        _, _, y0, g0 = arms["control"]
        assert all(
            torch.equal(a, b) for a, b in zip((y0, *g0), (y, *grads), strict=True)
        )
    del arms["control"]
    result = pair.measure(arms, labels, 12)
    groups, speed = pair.speed(result["groups"])
    worst = list(map(min, zip(*groups, strict=True)))
    print("routed", speed, worst, flush=True)
    return dict(
        bank=ref["bank"],
        nv=asdict(plan),
        mx_variant=ref["mx_variant"],
        device=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),
        seeds=[321, 322, 323],
        checks=checks,
        speed=speed,
        worst=worst,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experts", type=int, choices=(64, 128))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    ref = load(
        ROOT
        / ("hdxrepeat64.json" if a.experts == 64 else "banks/scale/profile/fused.json")
    )
    assert (
        str(torch.cuda.get_device_properties(0).uuid)
        == load(ROOT / "hdxrepeat64.json")["device"]
    )
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(ref)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
