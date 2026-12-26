"""Measure D512 QKV forward tile order with an unchanged training backward."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import median
from unittest.mock import patch

import torch

from rtx.configs.nvfp4 import NVFP4GemmConfig, NVFP4Problem
from rtx.kernels import nvfp4_gemm as kernel

from . import compare_d512_directions as bench

STRIPES = (1, 2, 3, 4, 6, 12)
TILES = ("projection_wide", "k256", "plain")
SHAPE = NVFP4Problem(32768, 1536, 512)


@dataclass(frozen=True, slots=True)
class Striped(NVFP4GemmConfig):
    """Experimental full N stripes, using the original coordinate function."""

    def rejection(self, problem):
        if (
            problem != SHAPE
            or type(self.grid_swizzle) is not int
            or self.grid_swizzle not in STRIPES
            or problem.n % (128 * self.grid_swizzle)
        ):
            return "Expected complete D512 QKV stripes"
        # Validate every other field against the canonical schedule.
        base = NVFP4GemmConfig(**(asdict(self) | {"grid_swizzle": 1}))
        if base.raster != "n" or base.mma_schedule != "pingpong":
            return "Expected dense N-stripe pingpong"
        return base.rejection(problem)


@contextmanager
def deploy(width):
    def wrap(original):
        def compile_for_shape(problem, cfg, *args, **kwargs):
            if problem == SHAPE:
                cfg = Striped(**(asdict(cfg) | {"grid_swizzle": width}))
            return original(problem, cfg, *args, **kwargs)

        return compile_for_shape

    with (
        patch.object(kernel, "compile_nvfp4_gemm", wrap(kernel.compile_nvfp4_gemm)),
        patch.object(
            kernel, "compile_wide_projection", wrap(kernel.compile_wide_projection)
        ),
    ):
        yield


def screen(ref, plans):
    args, _, (dy,) = bench.frozen.tuning.inputs("mx", "qkv", SHAPE.m, 512, 1280, 873)
    op = bench.dense_fn("nv", "qkv", plans["nv"]["qkv"], ref, SHAPE.m)
    hint = bench.full.BackwardDraws(bench.perf.layers.Layout(), SHAPE.m)
    hint.expected = hint.expected[2:3]
    with (
        bench.config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=hint,
        ),
        bench.space.dispatch(plans),
    ):
        anchor, back, y, _ = bench.pair.capture(op, args, dy)
    anchor.replay()
    rows = []
    graphs = []
    for width in STRIPES:
        for tile in TILES:
            p = plans["nv"]["qkv"] | {"f": tile}
            with deploy(width), bench.space.dispatch(plans), torch.no_grad():

                def step(tile=tile):
                    x, g, w = args
                    _, inv, a, sa, b, sb, f = bench.space.pre._produce(
                        x, g, w, "nv", False
                    )
                    return bench.space.pre._gemm(a, b, sa, sb, f, tile), inv

                step()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    actual, inv = step()
                graph.replay()
                if not torch.equal(actual.view(torch.uint8), y.view(torch.uint8)):
                    raise ValueError(("Output mismatch", width, tile))
                graphs.append((graph, actual, inv))
                rows.append({"width": width, "plan": p, "samples_us": []})
    # The common backward gives the next forward the same cache pressure.
    order = list(range(len(rows)))
    rng = Random(8401)
    for i in range(7):
        rng.shuffle(order)
        for idx in order:
            graph = graphs[idx][0]
            stamps = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(12)
            ]
            for start, end in stamps:
                back.replay()
                start.record()
                graph.replay()
                end.record()
            stamps[-1][1].synchronize()
            if i:
                rows[idx]["samples_us"].append(
                    sum(a.elapsed_time(b) for a, b in stamps) * 1000 / len(stamps)
                )
    for row in rows:
        print(
            "SCREEN",
            row["width"],
            row["plan"]["f"],
            round(median(row["samples_us"]), 3),
        )
    return rows


def run(dest):
    path = bench.ROOT.parent / "d512-m32-0.json"
    ref, plans, hashes = bench.frozen.load(path, bench.ROOT / "trials" / path.stem)
    if dest.exists() or ref["board"] != bench.perf.job.board():
        raise ValueError("Expected a new measurement on the original board")
    rows = screen(ref, plans)
    best = min(rows, key=lambda r: median(r["samples_us"]))
    plans["nv"]["qkv"] = best["plan"]
    torch.cuda.empty_cache()
    with deploy(best["width"]):
        result = bench.run_role("qkv", ref, plans)
    record = {
        "reference": bench.frozen.digest(path),
        "source": bench.frozen.digest(Path(__file__)),
        "board": ref["board"],
        "trials": hashes,
        "rows": rows,
        "choice": rows.index(best),
        "result": result,
    }
    with dest.open("x") as f:
        json.dump(record, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    bench.perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), bench.perf.batch.mixed.experiment():
        run(a.dest)
