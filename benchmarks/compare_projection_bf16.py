"""Compiled D512 training replays for K512 pack and consumer schedules."""

import argparse
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import compare_projection_live_slots as compare
from . import probe_projection_bf16 as native

live = compare.live
slots = live.slots
capture_standard = live.capture
BASE = (*slots.BASE, "clamp", 6)


def plans():
    # Two vs four K stages, 1 vs 2 allocated loader warps, and disjoint
    # output stores. Native packed and expanded errors compete with both
    # the original control and the same 12-warp geometry on FP16 decode.
    for stripe in (2, 1):
        for loaders, stages, mode in (
            (2, 2, "ring"),
            (1, 2, "ring"),
            (2, 4, "ring"),
            (1, 4, "ring"),
            (2, 2, "independent"),
            (2, 3, "independent"),
        ):
            count = 4 if mode == "independent" else 2
            for style, warps in (
                ("clamp", 6),
                ("clamp", 12),
                ("error", 12),
                ("expand", 12),
                ("error2", 6),
            ):
                yield stripe, loaders, stages, 64, 64, count, mode, style, warps


@lru_cache(maxsize=16)
def product(s):
    stripe, loaders, stages, m, n, count, _ = s
    if loaders == 2 and stages != 4:
        return slots.product(s)
    if stages == 2:
        return slots.compact.product(stripe, loaders)
    assert stages == 4 and count == 2
    arch = slots.cute.arch
    with (
        patch.object(arch, "setmaxregister_increase", lambda n: None),
        patch.object(arch, "setmaxregister_decrease", lambda n: None),
    ):
        return slots.probe.compile_variant(
            4, 2, stages, m, n, count, stripe, 1, loader_warps=loaders
        )


def capture(inputs, op, spec):
    *gemm, style, warps = spec
    pack = native.pack(warps, style)
    fn = product(tuple(gemm))
    adapter = SimpleNamespace(
        product=lambda _: fn, compact=SimpleNamespace(pack=lambda *_: pack)
    )
    with patch.object(live, "slots", adapter):
        return capture_standard(inputs, op, spec)


def sources():
    files = (__file__, native.__file__, compare.__file__, compare.depth.__file__)
    return {
        **slots.sources(),
        **{p.name: sha256(p.read_bytes()).hexdigest() for p in map(Path, files)},
    }


def run(screen, reverse):
    # Reuse the archive's exact RNG, graph depth, verification and timing protocol.
    adapter = SimpleNamespace(plans=plans, BASE=BASE, sources=sources)
    with patch.object(live, "slots", adapter), patch.object(live, "capture", capture):
        if screen is None:
            return live.run(reverse, False)
        return compare.run(screen, reverse)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--screen", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args.screen, args.reverse)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
