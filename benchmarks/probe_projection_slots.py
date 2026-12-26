"""Schedule the SM120 one-wave projection's epilogue by output tile.

CTA i owns one 128 x 128 result. The incumbent mapping assigns all 256
math lanes to each subtile via the MMA retile. No changes to K or rounding.
Store j -> C[j] in both new modes. Only the reference permits reuse.
First writes need no acquire. With disjoint slots each subtile has one
producer fence and one named barrier (6+j), consumed only by warp 0.
The unmodified tail drains all stores and joins the 256 math lanes.
"""

import argparse
import json
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cutlass
import torch
from cutlass import cute
from cutlass.cute import experimental as ext

from . import probe_projection_compact as compact

probe = compact.probe
BASE = (2, 2, 2, 64, 64, 2, "ring")
SHAPES = ((64, 64, 2), (64, 64, 4), (128, 64, 2), (64, 128, 2), (128, 128, 1))


class FirstUse(ext.TMAStorePipeline):
    def acquire_sync(self):
        # Grid covers each output exactly once. Schedule validation guarantees
        # that a slot has no earlier store in this CTA.
        return self


class Independent(FirstUse):
    def commit_sync(self):
        barrier = 6 + self.get_index()
        issuer = self.tma_warp_id

        @cute.jit
        def signal():
            cute.arch.fence_proxy("async.shared", space="cta")
            if cute.arch.warp_idx() == issuer:
                cute.arch.barrier(
                    barrier_id=barrier, number_of_threads=256, aligned=False
                )
            else:
                cute.arch.barrier_arrive(
                    barrier_id=barrier, number_of_threads=256, aligned=False
                )

        signal()
        return self


def plans():
    for stages in (2, 3):
        for stripe in (2, 1):
            for m, n, slots in SHAPES:
                for mode in ("ring", "first", "independent"):
                    if mode != "ring" and m * n * slots != 128 * 128:
                        continue
                    yield stripe, 2, stages, m, n, slots, mode


@lru_cache(maxsize=96)
def product(spec):
    if spec not in set(plans()):
        raise ValueError(spec)
    stripe, loaders, stages, m, n, slots, mode = spec
    if spec == BASE:
        return compact.product(stripe, loaders)
    with ExitStack() as stack:
        if mode != "ring":
            stack.enter_context(
                patch.object(
                    ext,
                    "TMAStorePipeline",
                    FirstUse if mode == "first" else Independent,
                )
            )
        for name in ("setmaxregister_increase", "setmaxregister_decrease"):
            stack.enter_context(patch.object(cute.arch, name, lambda n: None))
        # Distinct symbol names keep the retained PTX and cubins inspectable.
        kernel = type("Tiles" + "_".join(map(str, spec)), (probe.Cooperative,), {})
        return probe.compile_variant(
            4, 2, stages, m, n, slots, stripe, 1, kernel=kernel, loader_warps=loaders
        )


def build(x, w, spec, copies):
    if len(spec) == 8:
        return probe.default_build(x, w, spec, copies)
    return probe.build(x, w, compact.pack(6, "clamp"), product(spec), copies)


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                compact.__file__,
                compact.bits.__file__,
                probe.__file__,
                "rtx/kernels/pingpong.py",
                "rtx/kernels/eden_projection.py",
            ),
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    choices = list(plans())
    if a.smoke:
        choices = choices[:5]
    with torch.cuda.stream(torch.cuda.Stream()):
        start = perf_counter()
        result = probe.screen(choices, 8, build)
        result.update(
            seconds=perf_counter() - start,
            source=sources(),
            cutlass=cutlass.__version__,
        )
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
