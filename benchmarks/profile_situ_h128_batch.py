"""Measure projection, shared and routed SiTU phases for the larger training pools."""

import argparse
import json
from pathlib import Path

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule
from rtx.experimental_situ_step import published_situ_experts

from . import compare_situ_mx as pair
from .compare_situ_publish import summaries
from .compare_situ_published_model import settings
from .compare_situ_step import dynamic
from .report_situ_h128_batch import check, load
from .tune_situ_h128_front import directions


def bank(record):
    args, ids, inv, dy = pair.inputs(record["bank"])
    ref = pair.oracle(args, ids, inv, dy)
    peaks = summaries(args[1:3])
    mx = pair.mx_experts(record["mx_variant"], ids.shape[1])
    plan = SiTUExpertSchedule(**record["nv"])
    reverse = record["experts"] == 128

    def fp4(x, g, w, v):
        return published_situ_experts(
            x, g, w, (ids, v, inv), peaks, schedule=plan, reverse=reverse
        )

    def fp8(x, g, w, v):
        return dynamic("mx", mx, x, g, w, (ids, v, inv))

    labels = ("mx", "nv") if reverse else ("nv", "mx")
    graphs, checks = {}, {}
    for name in labels:
        torch.compiler.reset()
        torch.manual_seed(321)
        graphs[name] = pair.capture(fp8 if name == "mx" else fp4, args, dy)
        torch.manual_seed(321)
        checks[name] = pair.screen(graphs[name], ref)[1]
    result = pair.measure(graphs, labels, 12)
    groups, speed = pair.speed(result["groups"])
    worst = list(map(min, zip(*groups, strict=True)))
    print("routed", speed, worst, flush=True)
    return {"checks": checks, "speed": speed, "worst": worst, **result}


def run(source, output, *, scale=False):
    r = load(source)
    e, _, _, width, _ = r["bank"]
    device = str(torch.cuda.get_device_properties(0).uuid)
    if scale:
        from .report_situ_h128_scale import CONTROL, ROOT, hashes, verify

        name = {32768: "origin", 65536: "long"}[r["tokens"]]
        ref = load(CONTROL)
        verify(name, r, ref, ref["device"], hashes(r["tokens"]))
        if device != load(ROOT / "hdxorder64.json")["device"]:
            raise ValueError("Expected the second HOME GPU for scale component timings")
    else:
        check(r, e, r["tokens"])
        assert device == r["device"]
    assert str(torch.__version__) == r["torch"]
    result = {
        k: r[k]
        for k in ("bank", "nv", "mx_variant", "selected", "device", "torch", "tokens")
    }
    if scale:
        result.update(device=device, model_device=r["device"])
    result["routed"] = bank(r)
    for role in ("qkv", "out", "shared"):
        result[role] = directions(e, r["tokens"], width, role, r["selected"])
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scale", action="store_true")
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Use a fresh output")
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.source, a.out, scale=a.scale)
