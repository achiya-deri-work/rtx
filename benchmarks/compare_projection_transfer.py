"""Compare direct stores or cooperative products to the current D512 schedules."""

import argparse
import json
from functools import cache
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.experimental_direct_projection import direct_projection

from . import compare_projection_wave as wave
from .probe_projection_transfer import P, Packed, compile_store


def current(x, w, *, fwd, dw, parallel):
    return direct_projection(
        x,
        w,
        fwd="handoff_4" if fwd == "projection_wide" else "handoff_3",
        parallel=parallel,
        dw=dw,
    )


def trained(x, w, *, stages, dw):
    return direct_projection(
        x, w, fwd="handoff_4", dx=f"coop_{stages}", dw=dw, parallel="dw_first"
    )


def current_packed(x, w, *, fwd, dw, parallel):
    return direct_projection(x, w, fwd=fwd, dw=dw, parallel=parallel, prepack=True)


def cooperative_packed(x, w, *, stages, dw):
    return direct_projection(
        x, w, fwd=f"coop_{stages}", dw=dw, parallel="dw_first", prepack=True
    )


def run_packed(reverse):
    with (
        patch.object(wave, "direct_projection", current_packed),
        patch.object(wave, "wave", cooperative_packed),
    ):
        result = wave.run(reverse)
    for tag, plan in result["plans"].items():
        if tag.startswith("base"):
            plan.update(prepack=True)
        elif tag.startswith("wave"):
            plan.update(
                prepack=True, fwd="coop_" + str(plan.pop("stages")), parallel="dw_first"
            )
    return result


def run(reverse, vec):
    @cache
    def compile(p, k, stages, epi, slots):
        if (p, k, epi, slots) != (P, 128, (64, 64), 2):
            raise ValueError("Unexpected projection geometry")
        return compile_store(vec, stages)

    if vec == 0:
        with (
            patch.object(wave, "direct_projection", current),
            patch.object(wave, "wave", trained),
        ):
            result = wave.run(reverse)
    else:
        result = run_store(reverse, vec, compile)
    for tag, plan in result["plans"].items():
        if tag.startswith("base"):
            plan["fwd"] = (
                "handoff_4" if plan["fwd"] == "projection_wide" else "handoff_3"
            )
        if tag.startswith("wave"):
            if vec:
                plan.update(vec=vec, parallel="dw_first")
            else:
                plan.update(
                    dx="coop_" + str(plan.pop("stages")),
                    fwd="handoff_4",
                    parallel="dw_first",
                )
    result.update(
        torch=str(torch.__version__), device=torch.cuda.get_device_name(), store=vec
    )
    return result


def run_store(reverse, vec, compile):
    with (
        patch.object(wave, "FastPack", lambda *a: Packed(512, True, vec, 8)),
        patch.object(wave, "direct_projection", current),
        patch.object(wave, "compile_wave", compile),
    ):
        return wave.run(reverse)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--vec",
        type=int,
        choices=(0, 2, 4, 8, 16),
        default=0,
        help="0 tests cooperative dX, otherwise direct store width",
    )
    choice.add_argument("--prepack", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run_packed(a.reverse) if a.prepack else run(a.reverse, a.vec)
        a.dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
