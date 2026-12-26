"""Replay full H128 training graphs while changing square weight transposition."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_situ_moe as moe
from rtx.experimental_situ_eden import _SiTU

from .compare_situ_mx import capture, inputs, oracle, screen
from .compare_situ_step import dynamic, schedules
from .probe_situ_deferred import deferred, single, transpose

ORDERED = False


class Saved:
    def __init__(self, ctx, dy):
        self.dx_panel = ctx.dx_panel
        self.experts = ctx.experts
        self.grouped = ctx.grouped
        self.hidden = ctx.hidden
        self.joint_peaks = ctx.joint_peaks
        self.needs_input_grad = ctx.needs_input_grad
        self.plan = ctx.plan
        self.reverse_x = ctx.reverse_x
        saved = list(ctx.saved_tensors)
        gt, sg = transpose(saved[5], saved[6], self.experts, True, self.dx_panel, dy)
        wt, sw = transpose(
            saved[8], saved[9], self.experts, False, self.plan.down_panel, dy
        )
        saved[5], saved[6], saved[8], saved[9] = gt, sg, wt, sw
        self.saved_tensors = tuple(saved)


class Deferred(torch.autograd.Function):
    forward = staticmethod(_SiTU.forward)

    @staticmethod
    def backward(ctx, dy):
        return _SiTU.backward(Saved(ctx, dy if ORDERED else None), dy)


def run(idx, heights):
    shape, plans = schedules(idx, wide=True)
    plan = replace(plans["nv"], grouped_scales=True)
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    e = shape[0]

    def fn(x, gu, w, v):
        return dynamic("nv", plan, x, gu, w, (ids, v, inv))

    graphs = {0: capture(fn, args, dy)}
    data = {}
    for n in [0, *heights]:
        if n:
            for x, gate, panel in (
                (args[1], True, plan.dx_panel),
                (args[2], False, plan.down_panel),
            ):
                x = x.detach().flatten(0, 1)
                outer = x.abs().max().float().reshape(1) / 1536
                q, s = single(x, outer, e, gate, panel, n)
                qt, st = transpose(q, s, e, gate, panel)
                old = moe._square_weights(x, outer, e, gate, True, panel)
                for u, v in zip((q, s, qt, st), old, strict=True):
                    torch.testing.assert_close(
                        u.view(torch.uint8), v.view(torch.uint8), rtol=0, atol=0
                    )
            with (
                patch.object(moe, "_square_weights", partial(deferred, height=n)),
                patch.object(moe, "_SiTU", Deferred),
            ):
                graphs[n] = capture(fn, args, dy)
        data[n] = screen(graphs[n], ref)[0]
        print(idx, n, data[n], flush=True)
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip(args[:3], (1, 0.02, 0.02), strict=True):
                t.normal_(std=std)
            dy.normal_(std=0.01)
        for n, (f, b, y, grads) in graphs.items():
            torch.manual_seed(seed)
            f.replay()
            b.replay()
            if n == 0:
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                for u, v in zip(
                    (y, *grads), (graphs[0][2], *graphs[0][3]), strict=True
                ):
                    torch.testing.assert_close(u, v, rtol=0, atol=0)
    return {"shape": shape, "ms": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--ordered", action="store_true")
    a = p.parse_args()
    ORDERED = a.ordered
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            torch.compiler.reset()
            results.append(run(i, [16, 32, 64]))
            a.out.write_text(json.dumps(results, indent=2) + "\n")
