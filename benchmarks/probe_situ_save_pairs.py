"""Check coalesced BF16 pair stores with the existing 8x8 SiTU save layout."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import situ_eden

from . import probe_situ_gate_overlay as gate


@contextmanager
def selected(warps, stages, unroll, layout):
    cls, config = situ_eden.Fused, situ_eden.schedule

    def factory(p, c, mode, route_dot=False):
        if mode == "gate_tma_row" and layout:
            assert warps == 16 and not route_dot
            op = situ_eden.PairedSaveGate(p, c, mode)
            op.stripe4 = layout == 4
            return op
        return cls(p, c, mode, route_dot)

    def schedule(mode, w):
        if mode == "gate_tma_row":
            return replace(config(mode, warps), stages=stages, k_tile_unroll=unroll)
        return config(mode, w)

    situ_eden.compile_fused.cache_clear()
    try:
        with (
            patch.object(situ_eden, "Fused", factory),
            patch.object(situ_eden, "schedule", schedule),
        ):
            yield
    finally:
        situ_eden.compile_fused.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d", type=int, choices=(512, 768, 1024))
    p.add_argument("out", type=Path)
    p.add_argument("--experts", type=int, choices=(32, 128))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    shape = (1, 8192, 1, args.d, args.d * 5 // 2)
    if args.experts:
        shape = (args.experts, 1024, 4, args.d, 128)
    schedules = [
        (16, s, u, x) for x in (0, 3, 4) for s, u in ((3, 4), (3, 2), (2, 4), (2, 1))
    ]
    with (
        patch.object(gate, "cases", lambda _: [(shape,)]),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = gate.trial(0, True, "pair", variants=schedules, context=selected)
        result.update(
            device=str(torch.cuda.get_device_properties(0).uuid),
            torch=str(torch.__version__),
        )
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
