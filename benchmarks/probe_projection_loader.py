"""Isolated SM120 K512 loader probes. Apply the study patch in a temporary directory."""

import argparse
import json
from pathlib import Path

import torch

from . import probe_projection_warps as trial


def schedules(kind):
    if kind == "bulk":
        for span in (1, 2, 4):
            for late in (0, 1):
                for stripe in (1, 2):
                    yield 4, 2, 4, 64, 64, 2, stripe, 1, late, span
    else:
        for wait in (0, 1, 2):
            for stages, stripe in ((2, 1), (2, 2), (3, 1)):
                yield 4, 2, stages, 64, 64, 2, stripe, 1, wait, 0


def run(kind):
    if kind == "bulk":
        from bulk import ResidentStages
        from bulkpack import HandoffPack

        class Loader(ResidentStages, trial.Cooperative):
            load = "parallel"
            fixed_output = True
    else:
        if kind == "panel":
            from panel import PingPongGemm
            from panelpack import HandoffPack
        else:
            from issue import PingPongGemm

            HandoffPack = trial.HandoffPack

        class Loader(PingPongGemm):
            num_warp_groups = 1
            num_threads_per_wg = 256
            mma_warp_shape = (4, 2, 1)
            order_depth = 1
            single_turn = True
            defer_store_tail = True

    def build(x, w, spec, copies):
        base = len(spec) == 8
        if base:
            graph, out = trial.default_build(x, w, spec, copies)
        else:
            if kind == "bulk":
                Loader.late, Loader.span = spec[-2:]
            else:
                Loader.late_wait = spec[-2]
            kernel = trial.compile_variant(
                *spec[:8], kernel=Loader, loader_warps=0 if kind == "bulk" else 4
            )
            graph, out = trial.build(x, w, HandoffPack(512, True), kernel, copies)
        if kind == "bulk":
            # The data bytes are already swizzled for shared memory.
            return graph, out[1::2]
        if kind == "panel":

            def logical(q):
                if base:
                    return q.view(-1, 128, 4, 64)
                return q.view(-1, 4, 128, 64).transpose(1, 2)

            a, sa, b, sb, f, y = out
            out = logical(a), sa, logical(b), sb, f, y
        return graph, out

    return trial.screen(schedules(kind), 8, build)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("issue", "panel", "bulk"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args.kind)
        with args.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
