"""Try concurrent native CUDA uniform draws and dY preparation for D512.

Caller owns scratch and results. dY -> codes and corrected scales on the
caller. RNG -> uniforms on a second stream. Both complete before column
packing and stochastic scale rounding. No RNG state is hidden from AOT.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from rtx.experimental_direct_projection import (
    _axes_fake,
    _direct_axes,
    _direct_products,
    _gemm,
)
from rtx.experimental_eden_projection import _pack_pair
from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _aligned, _check_buffers, _dual_peaks_fake
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare

from .compare_eden_draw import uniform
from .compare_eden_pack import paired, validate
from .compare_situ_mx import capture, screen
from .direct_scale_probe import projection


@torch.library.custom_op(
    "rtx_probe::rng_overlap",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.nondeterministic_seeded,),
)
def draws_and_scales(
    y: torch.Tensor, x: torch.Tensor, w: torch.Tensor, caller_first: bool
) -> list[torch.Tensor]:
    _check_sm12x(y.device)
    m, n = y.shape
    d = x.shape[1]
    _aligned(m, n, d)
    _check_buffers(
        y.device,
        [y, x, w],
        [(y.shape, torch.bfloat16), ((m, d), torch.bfloat16), ((n, d), torch.bfloat16)],
    )
    y, x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (y, x, w))
    with torch.cuda.device(y.device):
        u = y.new_empty(m * n // 8 + 256, dtype=torch.float32)
        dummy = y.new_empty(128, dtype=torch.float32)
        qx, tx, qw, tw, peaks = _dual_peaks_fake(y, dummy, dummy)
        partial_max = peaks.new_empty(2 * (m * n // 4096))

        def gradients():
            launch(
                DualGradient(True, False),
                m,
                n,
                y,
                dummy,
                dummy,
                qx,
                tx,
                qw,
                tw,
                partial_max,
                peaks,
            )

        def draw():
            u.uniform_()

        _launch_paired(gradients, draw, (u,), y.device, caller_first=caller_first)
        _, ax, _, aw, fx, fw, *extra = _axes_fake(y, u, [x, w])
        rounding = RoundBoth(
            *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
        )
        launch(
            RoundAxes(rounding),
            m,
            d,
            x,
            w,
            *extra,
            tx,
            tw,
            *peaks.split(1),
            *u[256:].chunk(2),
            ax,
            aw,
            fx,
            fw,
        )
        return [qx, ax, qw, aw, fx, fw, *extra]


@draws_and_scales.register_fake
def fake(y, x, w, caller_first):
    return _axes_fake(y, y.new_empty(0, dtype=torch.float32), [x, w])


class Probe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mode):
        ctx.save_for_backward(x, w)
        ctx.mode = mode
        qx, ax, qw, aw, f = _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        return _gemm(
            qx, qw, ax, aw, f, "projection_wide" if w.shape[0] == 1536 else "plain"
        )

    @staticmethod
    def backward(ctx, y):
        x, w = ctx.saved_tensors
        if ctx.mode == "serial":
            u = uniform(y, y.numel() // 8 + 256)[256:]
            args = _direct_axes(y.contiguous(), u, [x, w])
        else:
            args = draws_and_scales(y.contiguous(), x, w, ctx.mode == "dy_first")
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = args
        dx, dw = _direct_products(
            [qx, wt, ax, wa, fx],
            [qw, xt, aw, xa, fw],
            "plain",
            "64x128" if w.shape[0] == 1536 else "64x64",
            False,
        )
        return dx, dw, None


def layer(x, w, *, mode):
    return Probe.apply(x, w, mode)


def compare(n, reverse):
    torch.manual_seed(713)
    x, w, y = [
        torch.randn(*s, device="cuda").mul_(a).bfloat16()
        for s, a in [((4096, 512), 1.0), ((n, 512), 0.02), ((4096, n), 0.01)]
    ]
    args = x.requires_grad_(), w.requires_grad_()
    graphs = {}
    modes = ("inductor", "serial", "dy_first", "rng_first")
    for mode in reversed(modes) if reverse else modes:
        fn = (
            partial(projection, mode="base")
            if mode == "inductor"
            else partial(layer, mode=mode)
        )
        torch.compiler.reset()
        graphs[mode] = capture(fn, args, y)
    for mode in ("dy_first", "rng_first"):
        validate(graphs["serial"], graphs[mode], x, w, y)
    for graph in graphs.values():
        graph[0].replay()
        before = torch.cuda.get_rng_state()
        graph[1].replay()
        dx, dw = [t.clone() for t in graph[3]]
        graph[1].replay()
        assert not torch.equal(dx, graph[3][0]) and not torch.equal(dw, graph[3][1])
        torch.cuda.set_rng_state(before)
        graph[1].replay()
        assert torch.equal(dx, graph[3][0]) and torch.equal(dw, graph[3][1])
    refs = x.float() @ w.float().T, y.float() @ w.float(), y.float().T @ x.float()
    trials = {mode: [] for mode in graphs}
    for mode in [*graphs, *reversed(graphs), *graphs, *reversed(graphs)]:
        ms, _ = screen(graphs[mode], refs)
        trials[mode].append(ms)
    from statistics import median

    selected = min(
        ("dy_first", "rng_first"), key=lambda k: median(row[-1] for row in trials[k])
    )
    print(
        n,
        selected,
        {k: round(median(t[-1] for t in v) * 1000, 3) for k, v in trials.items()},
        flush=True,
    )
    results = {}
    for k in ("serial", "inductor") if reverse else ("inductor", "serial"):
        results[k] = paired(graphs[k], graphs[selected])
        print(n, k, results[k]["speedup"], flush=True)
    return {
        "shape": [4096, 512, n],
        "ms": trials,
        "selected": selected,
        "paired": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (1536, 512) if a.reverse else (512, 1536):
            rows.append(compare(n, a.reverse))
            a.dest.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
