"""Check the in-pack register exchange across complete SiTU layers."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import cute

from rtx._frozen_situ import ForwardPlan, FrozenMX, FrozenNV
from rtx.kernels import situ_square_weights as square

from . import compare_situ_inference as inf
from .compare_situ_mx import capture, inputs, measure, mx_experts, oracle, screen, speed
from .compare_situ_pack_tiles import registered_tiles
from .compare_situ_step import dynamic, schedules
from .situ_gate_overlay import gate_schedule

Base = square.SquareWeights


class Order:
    @cute.jit
    def forward_row(self, row, rows):
        row = Base.forward_row(self, row, rows)
        if cutlass.const_expr(self.gate):
            row = (row & ~48) | ((row & 16) << 1) | ((row & 32) >> 1)
        return row


class Training(Order, square.SquareWeights):
    pass


class Snapshot(Order, square.ForwardSquareWeights):
    pass


@contextmanager
def exchange(stages, logical):
    if logical or not stages:
        yield
        return
    with (
        patch.object(square, "SquareWeights", Training),
        patch.object(square, "ForwardSquareWeights", Snapshot),
        gate_schedule(16, stages, 1, "register"),
    ):
        yield


def train(idx, logical, tma_control=False):
    shape, plans = schedules(idx, wide=True)
    if tma_control:
        plans["nv"] = replace(plans["nv"], gate="tma")
    xt, zt = registered_tiles(idx)
    plans["nv"] = replace(
        plans["nv"],
        grouped_scales=True,
        x_tile=xt,
        z_tile=zt,
        scatter_dy=True,
        dy_tile="64x64x256",
    )
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    scores = {}
    stages = 4 if idx == 6 and not logical else 3
    for name in ("original", "register", "mx"):
        key = "mx" if name == "mx" else "nv"

        plan = (
            replace(plans["nv"], gate="register" if logical else "tma")
            if name == "register"
            else plans[key]
        )

        def fn(x, g, w, v, key=key, plan=plan):
            return dynamic(key, plan, x, g, w, (ids, v, inv))

        torch.compiler.reset()
        with exchange(stages if name == "register" else 0, logical):
            graphs[name] = capture(fn, args, dy)
        scores[name] = screen(graphs[name], ref)
        print(idx, name, scores[name][0], flush=True)
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            for a, std in zip(args[:3], (1, 0.02, 0.02), strict=True):
                a.normal_(std=std)
            dy.normal_(std=0.01)
        for name in ("original", "register"):
            torch.manual_seed(seed)
            f, b, y, grads = graphs[name]
            f.replay()
            b.replay()
            if name == "original":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close(
                    (y, grads), graphs["original"][2:], rtol=0, atol=0
                )
    result = {}
    for left in ("original", "mx"):
        pair = measure(graphs, (left, "register"), 16)
        ratios, gain = speed(
            [
                [["mx" if k == left else "nv", *times] for k, *times in group]
                for group in pair["groups"]
            ]
        )
        result[left] = dict(pair, ratios=ratios, speedup=gain)
        print(idx, left, gain, flush=True)
    return {
        "shape": shape,
        "stages": stages,
        "logical": logical,
        "scores": scores,
        "nv": asdict(plans["nv"]),
        "mx": plans["mx"].to_dict(),
        "pairs": result,
    }


@torch.inference_mode()
def frozen(idx, logical):
    shape = inf.SHAPES[idx]
    (x, gu, w, v), ids, inv, _ = inputs(shape)
    graphs = {}
    outputs = {}
    owners = []
    for name in ("original", "register", "mx"):
        torch.compiler.reset()
        args = (x, ids, v, inv)
        with exchange(3 if name == "register" else 0, logical):
            if name == "mx":
                net = FrozenMX(gu, w, mx_experts(1, shape[1]))
            else:
                net = FrozenNV(gu, w)
                args += (
                    ForwardPlan(
                        gate="register" if logical and name == "register" else "tma",
                        scatter=shape[1] % 128 == 0,
                    ),
                )
            graphs[name], outputs[name] = inf.capture(net, args)
            owners.append(net)
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        x.normal_()
        for graph in graphs.values():
            graph.replay()
        torch.testing.assert_close(
            outputs["original"], outputs["register"], atol=0, rtol=0
        )
    pairs = {}
    for name in ("original", "mx"):
        pairs[name] = inf.measure({"A": graphs[name], "B": graphs["register"]}, 64)
        print(idx, name, pairs[name]["ms"], pairs[name]["speedup"], flush=True)
    return {"shape": shape, "stages": 3, "logical": logical, "pairs": pairs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--logical", action="store_true")
    p.add_argument("--tma-control", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh path")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            rows.append(
                frozen(idx, a.logical)
                if a.frozen
                else train(idx, a.logical, a.tma_control)
            )
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
