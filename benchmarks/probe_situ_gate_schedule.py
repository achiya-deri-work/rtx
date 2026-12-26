"""Vary only the H128 gate mainloop in complete dynamic training graphs."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import situ_eden

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic, schedules


def study(idx):
    shape, plans = schedules(idx, wide=True)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    plan = replace(plans["nv"], gate="tma", grouped_scales=True)

    def fn(x, g, w, v):
        return dynamic("nv", plan, x, g, w, (ids, v, inv))

    schedule = situ_eden.schedule
    graphs = {}
    screen_ms = {}
    k = shape[3]
    for n, (warps, stages, unroll, ld) in enumerate(
        [
            (16, 3, 4, 4),
            (16, 2, 2, 4),
            (16, 3, k // 128, 4),
            (16, 3, k // 128, 2),
            (16, 3, 1, 4),
            (16, 3, 2, 4),
            (8, 3, k // 128, 4),
            (8, 2, 2, 4),
        ]
    ):
        key = f"{warps}-{stages}-{unroll}-{ld}"
        if key in graphs:
            continue
        cfg = replace(
            schedule("gate_tma_row", warps),
            stages=stages,
            k_tile_unroll=unroll,
            a_ldmatrix_matrices=ld,
            b_ldmatrix_matrices=ld,
        )

        def build(mode, w, cfg=cfg):
            if mode == "gate_tma_row":
                return cfg
            return schedule(mode, w)

        situ_eden.compile_fused.cache_clear()
        with patch.object(situ_eden, "schedule", build):
            graph = capture(fn, args, dy)
        screen_ms[key] = screen(graph, ref)[0]
        graphs[key] = graph
        if n == 0:
            first = graph
        for seed in (711, 712, 713):
            torch.manual_seed(seed)
            for g in (first, graph):
                torch.manual_seed(seed)
                g[0].replay()
                g[1].replay()
                if g is first:
                    state = torch.cuda.get_rng_state()
                else:
                    assert torch.equal(state, torch.cuda.get_rng_state())
            for a, b in zip((first[2], *first[3]), (graph[2], *graph[3]), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        print(idx, key, screen_ms[key], flush=True)
    chosen = min(screen_ms, key=lambda k: screen_ms[k][0])
    result = {"shape": shape, "screen_ms": screen_ms, "chosen": chosen}
    if chosen != next(iter(graphs)):
        pair = measure({"mx": first, "nv": graphs[chosen]}, ("mx", "nv"), 12)
        ratios, sp = speed(pair["groups"])
        pair["groups"] = [
            [["standard" if x == "mx" else "challenger", *vs] for x, *vs in group]
            for group in pair["groups"]
        ]
        pair["ms"] = {"standard": pair["ms"]["mx"], "challenger": pair["ms"]["nv"]}
        result.update(**pair, ratios=ratios, speedup=sp)
        print(idx, chosen, sp, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            torch.compiler.reset()
            rows.append(study(i))
            a.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
