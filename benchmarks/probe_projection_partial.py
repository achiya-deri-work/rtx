"""Measure saving just the X or W columns for the D512 O projection."""

import argparse
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.configs.nvfp4 import NVFP4Problem
from rtx.experimental_direct_projection import (
    _direct_pack,
    _direct_products,
    direct_projection,
)
from rtx.experimental_situ_eden import _alloc, _check_buffers, _dual_peaks_fake
from rtx.fp4 import _check_sm12x, _packed_fp4_view
from rtx.kernels.eden_direct import RoundAxes, RoundBoth, SaveBoth
from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.eden_projection import HandoffPack
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.nvfp4_gemm import compile_handoff_projection
from rtx.kernels.situ_eden import prepare

from .compare_eden_pack import validate
from .compare_projection_retention import compare
from .compare_situ_mx import capture, screen


@dataclass(frozen=True)
class Partial(SaveBoth):
    rows: HandoffPack
    save_x: bool
    trigger: bool

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        # First issue the longer CTAs doing two fits per element.
        full = m if cutlass.const_expr(self.save_x) else n
        single = n if cutlass.const_expr(self.save_x) else m
        self.partial(x, args, m, n).launch(
            grid=(full // 8 + single // 4, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def partial(self, x, args, m: Int32, n: Int32):
        w, qx, sx, qw, sw, qt, st, f = args
        if cutlass.const_expr(self.trigger):
            nvvm.griddepcontrol("launch_dependents")
        block = cute.arch.block_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((32, 128), stride=(128, 1))
        )
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (block == 0) & (cute.arch.thread_idx()[0] == 0):
            f[0], f[1] = fx, fw
        if cutlass.const_expr(self.save_x):
            if block < m // 8:
                self.tile(x, qx, sx, qt, st, fx, m, Int32(512), block, scratch)
            else:
                self.rows.pack(
                    w, qw, sw, (block - m // 8) * 8 + cute.arch.warp_idx(), fw
                )
        else:
            if block < n // 8:
                self.tile(w, qw, sw, qt, st, fw, n, Int32(512), block, scratch)
            else:
                self.rows.pack(
                    x, qx, sx, (block - n // 8) * 8 + cute.arch.warp_idx(), fx
                )


@dataclass(frozen=True)
class Remaining(RoundAxes):
    pack_x: bool

    @cute.jit
    def __call__(self, z, args, m: Int32, k: Int32, stream):
        count = self.rounding.op.extra + self.rounding.second.extra
        self.remaining(z, args, m, k).launch(
            grid=(count + z.shape[0] // 2048, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def remaining(self, z, args, m: Int32, k: Int32):
        qt, st, tx, tw, mx, mw, ux, uw, sx, sw, fx, fw = args
        block = cute.arch.block_idx()[0]
        first = self.rounding.op.extra
        count = first + self.rounding.second.extra
        if block < count:
            if block < first:
                self.rounding.emit(tx, mx, ux, sx, fx, block, Float32(1 / 1024), False)
            else:
                self.rounding.emit(
                    tw, mw, uw, sw, fw, block - first, Float32(1 / 128), True
                )
        else:
            scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout(2048)
            )
            outer = (
                Float32(1 / 128)
                if cutlass.const_expr(self.pack_x)
                else Float32(1 / 1024)
            )
            self.column(z, qt, st, outer, m, k, block - count, scratch)


def check(x, w):
    _check_sm12x(x.device)
    if (
        torch.cuda.get_device_capability(x.device) != (12, 0)
        or torch.cuda.get_device_properties(x.device).multi_processor_count < 128
    ):
        raise ValueError("Expected one SM120 wave")
    _check_buffers(
        x.device, [x, w], [((4096, 512), torch.bfloat16), ((512, 512), torch.bfloat16)]
    )


@torch.library.custom_op(
    "rtx_probe::partial_projection", mutates_args=(), device_types="cuda"
)
def project(
    x: torch.Tensor, w: torch.Tensor, save_x: bool, stages: int, trigger: bool
) -> list[torch.Tensor]:
    check(x, w)
    if stages not in (3, 4):
        raise ValueError("Invalid pipeline")
    with torch.cuda.device(x.device):
        x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (x, w))
        m, k = x.shape
        n = w.shape[0]
        qx, sx = _alloc(x, m, k)
        qw, sw = _alloc(w, n, k)
        f = x.new_empty(2, dtype=torch.float32)
        y, qt, st = outputs(x, w, save_x, stages, trigger)
        fn = compile_handoff_projection(
            NVFP4Problem(m, n, k), stages, x.device.index, wait_for_pack=trigger
        )
        op = Partial(HandoffPack(512, True), save_x, trigger)
        launch(op, m, n, x, w, qx, sx, qw, sw, qt, st, f)
        fn(
            _packed_fp4_view(qx),
            _packed_fp4_view(qw),
            sx.view(m // 128, 4, 1024),
            sw.view(n // 128, 4, 1024),
            y,
            f,
        )
        return [y, qt, st]


@project.register_fake
def outputs(x, w, save_x, stages, trigger):
    z = x if save_x else w
    return [x.new_empty(x.shape[0], w.shape[0]), *_alloc(z, *z.T.shape)]


@torch.library.custom_op(
    "rtx_probe::partial_round", mutates_args=(), device_types="cuda"
)
def axes(
    y: torch.Tensor, u: torch.Tensor, z: torch.Tensor, pack_x: bool
) -> list[torch.Tensor]:
    _check_sm12x(y.device)
    _check_buffers(
        y.device,
        [y, u, z],
        [
            ((4096, 512), torch.bfloat16),
            ((262144,), torch.float32),
            ((4096 if pack_x else 512, 512), torch.bfloat16),
        ],
    )
    y, u, z = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (y, u, z))
    m, n = y.shape
    dummy = u[:128]
    qx, tx, qw, tw, peaks = _dual_peaks_fake(y, dummy, dummy)
    partials = peaks.new_empty(2 * (m * n // 4096))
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
        partials,
        peaks,
    )
    _, ax, _, aw, fx, fw, qt, st = grad_out(y, u, z, pack_x)
    rounding = RoundBoth(
        *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    )
    launch(
        Remaining(rounding, pack_x),
        *z.shape,
        z,
        qt,
        st,
        tx,
        tw,
        *peaks.split(1),
        *u.chunk(2),
        ax,
        aw,
        fx,
        fw,
    )
    return [qx, ax, qw, aw, fx, fw, qt, st]


@axes.register_fake
def grad_out(y, u, z, pack_x):
    return [
        *_alloc(y, *y.shape),
        *_alloc(y, *y.T.shape),
        u.new_empty(2),
        u.new_empty(2),
        *_alloc(z, *z.T.shape),
    ]


class PartialProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, save_x, stages, trigger):
        y, qt, st = project(x, w, save_x, stages, trigger)
        ctx.save_for_backward(qt, st, w if save_x else x)
        ctx.save_x = save_x
        return y

    @staticmethod
    def backward(ctx, y):
        qt, st, z = ctx.saved_tensors
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        qx, ax, qw, aw, fx, fw, other, sc = axes(
            y.contiguous(), draws[256:], z, not ctx.save_x
        )
        xt, xa, wt, wa = (qt, st, other, sc) if ctx.save_x else (other, sc, qt, st)
        dx, dw = _direct_products(
            [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw], "coop_3", "64x64", False
        )
        return dx, dw, None, None, None


def run(path, reverse):
    torch.manual_seed(738)
    x = torch.randn(4096, 512, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(512, 512, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn_like(x).mul_(0.01)
    plans = {
        f"{bank}{s}{int(trigger)}": (bank, s, trigger)
        for bank in ["x", "w"]
        for s in [3, 4]
        for trigger in (False, True)
    }
    plans.update({f"base{s}": ("base", s, True) for s in [3, 4]})
    order = list(plans)[::-1] if reverse else list(plans)
    graphs = {}
    for name in order:
        bank, stage, trigger = plans[name]
        torch.compiler.reset()
        if bank == "base":
            fn = partial(
                direct_projection,
                fwd=f"handoff_{stage}",
                dx="coop_3",
                dw="64x64",
                parallel="dw_first",
            )
        else:

            def fn(x, w, save=bank == "x", s=stage, t=trigger):
                return PartialProjection.apply(x, w, save, s, t)

            _, p, a = project(x.detach(), w.detach(), bank == "x", stage, trigger)
            ref = _direct_pack(x.detach(), w.detach())
            start = 4 if bank == "x" else 6
            for actual, expected in zip((p, a), ref[start : start + 2], strict=True):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        graphs[name] = capture(fn, (x, w), dy)
        print("compiled", name, flush=True)
    checks = {
        k: validate(graphs["base4"], v, x, w, dy)
        for k, v in graphs.items()
        if k != "base4"
    }
    refs = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    trials = {k: [] for k in graphs}
    for k in order + order[::-1]:
        trials[k].append(screen(graphs[k], refs)[0])
    selected = {
        bank: min(
            (k for k in graphs if plans[k][0] == bank),
            key=lambda k: median(row[0] for row in trials[k]),
        )
        for bank in ("base", "x", "w")
    }
    print(selected, trials, flush=True)
    data = {
        "shape": [4096, 512, 512],
        "reverse": reverse,
        "torch": str(torch.__version__),
        "plans": plans,
        "trials": trials,
        "selected": selected,
        "seeds": checks,
        "pairs": {},
    }
    for bank in ("w", "x") if reverse else ("x", "w"):
        data["pairs"][bank] = compare(
            graphs[selected["base"]], graphs[selected[bank]], reverse
        )
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.dest, a.reverse)
