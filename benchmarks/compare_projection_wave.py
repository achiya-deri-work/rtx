"""Held-out full training graphs for the one-wave D512 O schedules."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_direct_projection import (
    _direct_axes,
    _direct_products,
    direct_projection,
)
from rtx.experimental_eden_projection import _pack_pair_fake
from rtx.experimental_situ_eden import _check_buffers
from rtx.fp4 import _check_sm12x, _packed_fp4_view
from rtx.fp8 import MXFP8Problem
from rtx.kernels.mxfp8_saved import launch

from .compare_eden_pack import paired, validate
from .compare_situ_mx import capture, screen
from .probe_eden_pack import FastPack
from .probe_projection_wave import P, compile_wave
from .tune_eden_projection import plan


@torch.library.custom_op("rtx_probe::single_wave", mutates_args=(), device_types="cuda")
def single_wave(x: torch.Tensor, w: torch.Tensor, stages: int) -> torch.Tensor:
    _check_sm12x(x.device)
    _check_buffers(
        x.device, [x, w], [((P.m, P.k), torch.bfloat16), ((P.n, P.k), torch.bfloat16)]
    )
    if stages not in (3, 4):
        raise ValueError("Expected three or four stages")
    x, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, w))
    with torch.cuda.device(x.device):
        fn = compile_wave(P, 128, stages, (64, 64), 2)
        qx, ax, qw, aw, f = _pack_pair_fake(
            x, w, x.new_empty(0, dtype=torch.float32), True
        )
        y = x.new_empty((P.m, P.n))
        launch(FastPack(P.k, True, "rcp"), P.m, P.n, x, w, f, qx, ax, qw, aw)
        fn(
            _packed_fp4_view(qx),
            _packed_fp4_view(qw),
            ax.view(P.m // 128, 4, 1024),
            aw.view(P.n // 128, 4, 1024),
            y,
            f,
        )
        return y


@single_wave.register_fake
def fake(x, w, stages):
    return x.new_empty((x.shape[0], w.shape[0]))


class Wave(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, stages, dw):
        ctx.save_for_backward(x, w)
        ctx.dw = dw
        return single_wave(x, w, stages)

    @staticmethod
    def backward(ctx, y):
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)[
            256:
        ]
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = _direct_axes(
            y.contiguous(), draws, list(ctx.saved_tensors)
        )
        dx, dw = _direct_products(
            [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw], "plain", ctx.dw, False
        )
        return dx, dw, None, None


def wave(x, w, *, stages, dw):
    return Wave.apply(x, w, stages, dw)


def run(reverse):
    torch.manual_seed(732)
    x, w, y = [
        torch.randn(*s, device="cuda").mul_(a).bfloat16()
        for s, a in [((4096, 512), 1.0), ((512, 512), 0.02), ((4096, 512), 0.01)]
    ]
    args = x.requires_grad_(), w.requires_grad_()
    calls = {}
    cfg = {}
    for i in range(4):
        dw = ("64x64", "64x128")[i % 2]
        calls["mx" + str(i)], cfg["mx" + str(i)] = plan(
            "mx", i, MXFP8Problem(P.m, P.n, P.k)
        )
        for method, fn, params in (
            (
                "base",
                direct_projection,
                {
                    "fwd": "plain" if i < 2 else "projection_wide",
                    "parallel": "dw_first",
                    "dw": dw,
                },
            ),
            ("wave", wave, {"stages": 3 + i // 2, "dw": dw}),
        ):
            name = method + str(i)
            cfg[name] = params
            calls[name] = partial(fn, **params)
    graphs = {}
    for name in reversed(calls) if reverse else calls:
        torch.compiler.reset()
        graphs[name] = capture(calls[name], args, y)
    checks = {}
    for name, graph in graphs.items():
        if name.startswith("wave"):
            checks[name] = validate(graphs["base0"], graph, x, w, y)
    refs = x.float() @ w.float().T, y.float() @ w.float(), y.float().T @ x.float()
    trials = {k: [] for k in graphs}
    for k in [*graphs, *reversed(graphs)]:
        torch.manual_seed(327)
        trials[k].append(screen(graphs[k], refs)[0])
    selected = {
        m: min(
            (k for k in graphs if k.startswith(m)),
            key=lambda k: median(t[-1] for t in trials[k]),
        )
        for m in ("mx", "base", "wave")
    }
    results = {}
    for m in ("base", "mx") if reverse else ("mx", "base"):
        results[m] = paired(graphs[selected[m]], graphs[selected["wave"]])
        print(selected, m, results[m]["speedup"], flush=True)
    return {
        "reverse": reverse,
        "plans": cfg,
        "shape": [P.m, P.k, P.n],
        "checked_seeds": checks,
        "ms": trials,
        "selected": selected,
        "pairs": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        a.dest.write_text(json.dumps(run(a.reverse), indent=2, allow_nan=False) + "\n")
