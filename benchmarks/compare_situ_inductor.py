"""Registered E32 compiler pass vs the generic backward and all-MXFP8 control."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch._inductor import config

from rtx.experimental_situ_inductor import E32SiTUBackward, e32_schedule
from rtx.experimental_situ_step import published_situ_experts

from . import compare_situ_mx as pair
from .compare_d512_native import exact
from .compare_situ_one_pass import config as control
from .compare_situ_publish import summaries
from .compare_situ_step import dynamic


def run(tokens, reverse, published):
    shape, _, mx, _ = control(0 if tokens == 8192 else 5)
    work = pair.inputs(shape)
    args, ids, inv, dy = work
    peaks = summaries(args[1:3])
    plan = e32_schedule(tokens)
    if tokens == 8192 and not published:
        plan = replace(plan, overlap_scan="parallel_stream")
    opts = {}
    if published:
        root = (
            Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep/e32_peaks"
        )
        records = [json.loads((root / f"reload{i}.json").read_text()) for i in (0, 1)]
        opts = next(
            row["selected"]
            for data in records
            if data["device"] == str(torch.cuda.get_device_properties(0).uuid)
            and data["torch"] == str(torch.__version__)
            for row in data["rows"]
            if row["shape"] == list(shape)
        )

    def nv(x, g, w, v):
        if published:
            return published_situ_experts(
                x, g, w, (ids, v, inv), peaks, schedule=plan, **opts
            )
        return dynamic("nv", plan, x, g, w, (ids, v, inv))

    def baseline(x, g, w, v):
        return dynamic("mx", mx, x, g, w, (ids, v, inv))

    rewrite = E32SiTUBackward()
    reference = pair.oracle(*work)
    arms, checks, peak_bytes = {}, {}, {}
    for key in ("mx", "prior", "nv")[:: -1 if reverse else 1]:
        torch.compiler.reset()
        torch.manual_seed(714)
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        with config.patch(
            post_grad_custom_pre_pass=rewrite if key == "nv" else None,
            fx_graph_cache=False,
            fallback_random=False,
        ):
            arms[key] = pair.capture(baseline if key == "mx" else nv, args, dy)
        peak_bytes[key] = torch.cuda.max_memory_allocated() - start
        torch.manual_seed(314)
        checks[key] = pair.screen(arms[key], reference)[1]
    assert rewrite.counts == {"routed": 1, "gate": 1, "down": 1, "bytes": tokens * 1152}
    del reference
    exact(arms, args, dy)
    with torch.no_grad():
        torch.manual_seed(803)
        args[0].normal_()
        dy.normal_(std=0.01)
    pairs = {}
    for base in ("prior", "mx")[:: -1 if reverse else 1]:
        data = pair.measure(arms, (base, "nv")[:: -1 if reverse else 1], 16)
        ratios, speed = pair.speed(
            [
                [("mx" if key == base else "nv", *times) for key, *times in group]
                for group in data["groups"]
            ]
        )
        print(tokens, published, base, speed, flush=True)
        pairs[base] = {**data, "ratios": ratios, "speed": speed}
    exact(arms, args, dy)
    return {
        "shape": shape,
        "published": published,
        "preparation": opts,
        "reverse": reverse,
        "schedule": asdict(plan),
        "mx": mx.to_dict(),
        "counts": dict(rewrite.counts),
        "checks": checks,
        "peak_bytes": peak_bytes,
        "pairs": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--tokens", nargs="+", type=int, choices=(4096, 8192), default=[8192, 4096]
    )
    p.add_argument("--published", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = {
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "runs": [],
        }
        for n in a.tokens:
            results["runs"].append(run(n, a.reverse, a.published))
            a.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
