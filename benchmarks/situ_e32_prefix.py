"""Exact E32 alternatives for the interval before the first SiTU product."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import cute

from rtx import experimental_situ_step as step
from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _product
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_grouped_scatter import WarpScatter
from rtx.kernels.situ_published import PackedPeaks, PublishedReduction, PublishedTail
from rtx.kernels.situ_square_weights import StreamingSquareWeights


@dataclass(frozen=True)
class Banks:
    gate: StreamingSquareWeights
    down: StreamingSquareWeights
    reverse: bool
    early: int

    @cute.jit
    def __call__(self, g, args, m, d, stream):
        self.pack(g, args).launch(
            grid=(1024 + self.early, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def pack(self, g, args):
        i = cute.arch.block_idx()[0]
        if i < self.early:
            block = i
            if cutlass.const_expr(self.reverse):
                block = 511 - i
            self.down.pack_block(args[0], args[6:11], block)
        else:
            block = i - self.early
            if cutlass.const_expr(self.reverse):
                block = 1023 - block
            self.gate.pack_block(g, args[1:6], block)


@torch.library.custom_op("rtx_study::e32_prefix", mutates_args=(), device_types="cuda")
def prefix(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    gp: torch.Tensor,
    wp: torch.Tensor,
    inv: torch.Tensor,
    dx: int,
    panel: int,
    reverse: bool,
    early: int,
    gate: str,
    mode: str,
    warps: int,
    compiled: bool,
) -> list[torch.Tensor]:
    out = fake(
        x, g, w, gp, wp, inv, dx, panel, reverse, early, gate, mode, warps, compiled
    )
    r, f = out[:2]
    n, d = x.shape
    assert all(
        t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, g, w, gp, wp, inv)
    )
    peaks = PackedPeaks(d, 128, 32 * d, 0.5, compiled, True, 32, published=True)
    if mode == "packed":
        launch(
            peaks,
            n,
            d,
            x,
            gp,
            wp,
            r,
            r.new_empty(0),
            r.new_empty(n + peaks.weight_chunks),
            f,
        )
    elif mode == "joint":
        r, f = step._published_peaks(x, gp, wp, 32, compiled, warps)
    else:
        f.zero_()
    if mode in ("packed", "joint"):
        return [
            r,
            f,
            *step._published_grid(
                x, g, w, r, f, inv, dx, panel, reverse, False, early, gate
            ),
        ]
    bank = Banks(
        StreamingSquareWeights(256, d, True, True, dx),
        StreamingSquareWeights(d, 128, False, True, panel),
        reverse,
        early * 128,
    )
    packed = out[2:14]

    def inputs():
        launch(PublishedReduction(peaks, "input", warps), n, d, x, gp, wp, r, f)
        launch(WarpScatter(d, 4), n, d, x, f, r, inv, *packed[8:])

    def weights():
        launch(
            PublishedReduction(peaks, "bank", warps),
            peaks.weight_chunks,
            d,
            x,
            gp,
            wp,
            r,
            f,
        )
        launch(bank, n, d, g, w, f[1:2], *packed[:4], f[3:], *packed[4:8])

    _launch_paired(
        inputs,
        weights,
        (x, g, w, gp, wp, r, f, *packed[:8]),
        x.device,
        caller_first=mode == "input",
    )
    if gate:

        def project():
            packed.extend(
                _product(
                    packed[8],
                    packed[0],
                    packed[9],
                    packed[1],
                    f[:2],
                    [packed[10]],
                    "gate_" + gate + "_row",
                    16,
                    experts=32,
                )
            )

        def tail():
            launch(
                PublishedTail(bank.down, 512, bank.early, reverse),
                32 * d,
                128,
                w,
                f[3:],
                *packed[4:8],
            )

        _launch_paired(project, tail, (w, f, *packed[4:8]), x.device, caller_first=True)
    return [r, f, *packed]


@prefix.register_fake
def fake(x, g, w, gp, wp, inv, dx, panel, reverse, early, gate, mode, warps, compiled):
    assert x.shape in ((8192, 512), (4096, 512)) and inv.shape == (x.shape[0], 4)
    assert g.shape == (32, 256, 512) and w.shape == (32, 512, 128)
    assert mode in ("input", "bank", "packed", "joint") and warps in (4, 16)
    step._validate_weights(g, w)
    assert inv.dtype == torch.int64 and inv.device == x.device == g.device
    assert all(p in (0, 128, 256, 512) for p in (dx, panel))
    r, f = step._published_peaks_fake(x, gp, wp, 32, compiled)
    return [
        r,
        f,
        *step._published_grid_fake(
            x, g, w, r, f, inv, dx, panel, reverse, False, early, gate
        ),
    ]


def run(x, g, w, route, plan, peaks, mode, warps, reverse, early_quarters):
    if mode in ("joint", "base"):
        return step.published_situ_experts(
            x,
            g,
            w,
            route,
            peaks,
            schedule=plan,
            reverse=reverse,
            early_quarters=early_quarters,
            peak_warps=warps if mode == "joint" else 0,
        )
    step._validate_published(x, g, w, route, peaks, plan, reverse, False)
    with torch.no_grad():
        packed = prefix(
            x,
            g,
            w,
            *peaks,
            route[2],
            plan.dx_panel,
            plan.down_panel,
            reverse,
            early_quarters,
            plan.gate if early_quarters < 4 else "",
            mode,
            warps,
            torch.compiler.is_compiling(),
        )
    return step._apply(x, g, w, route, plan, tuple(packed))
