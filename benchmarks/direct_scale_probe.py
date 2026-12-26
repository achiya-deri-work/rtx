"""Isolate forward scale refitting and nearest rounding of MS-EDEN scales.

Only for aligned, fixed-outer projection experiments. Keep the sequence of
random draws identical in all training comparisons, including nearest arms.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int16, Int32, Uint8, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_direct_projection import (
    _axes_fake,
    _direct_axes,
    _direct_products,
    _gemm,
)
from rtx.experimental_eden_projection import _pack_pair, _pack_pair_fake
from rtx.experimental_situ_eden import _aligned, _check_buffers, _dual_peaks_fake
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.eden_projection import PairPack
from rtx.kernels.mxfp8_saved import launch, load_bf4
from rtx.kernels.situ_eden import Prepare


@dataclass(frozen=True)
class Fit(PairPack):
    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        s6 = self._e4m3_scale(peak / (Float32(6) * outer))
        s4 = self._e4m3_scale(peak / (Float32(4) * outer))
        e6, word = self._candidate(values, s6.to(Float32) * outer, False)
        e4, alt = self._candidate(values, s4.to(Float32) * outer, False)
        if e4 < e6:
            word = alt
        dot, norm = Float32(0), Float32(0)
        for i in cutlass.range_constexpr(4):
            a, b = self._decode_native_pair(Int32((word >> (8 * i)) & 0xFF))
            dot += a * values[2 * i] + b * values[2 * i + 1]
            norm += a * a + b * b
        dot += cute.arch.shuffle_sync_bfly(dot, 16)
        norm += cute.arch.shuffle_sync_bfly(norm, 16)
        scale = self._e4m3_scale(dot / (outer * cute.arch.fmax(norm, Float32(0.25))))
        return word, scale.bitcast(Uint8)


class Nearest(Prepare):
    @cute.jit
    def round_word(self, tmp, scale, uniforms, i):
        src = load_bf4(tmp, i)
        word = Int32(0)
        for j in cutlass.range_constexpr(2):
            pair = nvvm.inline_ptx_hl(
                "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[Int16],
                read_only_args=[src[2 * j] / scale, src[2 * j + 1] / scale],
            )
            word |= Int32(pair) << (16 * j)
        return word


@torch.library.custom_op("rtx_probe::refit", mutates_args=(), device_types="cuda")
def _refit(x: torch.Tensor, w: torch.Tensor) -> list[torch.Tensor]:
    _check_sm12x(x.device)
    m, d = x.shape
    n = w.shape[0]
    _aligned(m, n, d)
    _check_buffers(
        x.device, [x, w], [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
    )
    x, w = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, w))
    out = _fit_fake(x, w)
    launch(Fit(d, True), m, n, x, w, out[-1], *out[:4])
    return out


@_refit.register_fake
def _fit_fake(x, w):
    return _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)


@torch.library.custom_op("rtx_probe::nearest", mutates_args=(), device_types="cuda")
def _nearest(
    y: torch.Tensor, draws: torch.Tensor, sources: list[torch.Tensor]
) -> list[torch.Tensor]:
    _check_sm12x(y.device)
    m, n = y.shape
    x, w = sources
    d = x.shape[1]
    _aligned(m, n, d)
    _check_buffers(
        y.device,
        [y, draws, x, w],
        [
            (y.shape, torch.bfloat16),
            ((draws.numel(),), torch.float32),
            ((m, d), torch.bfloat16),
            ((n, d), torch.bfloat16),
        ],
    )
    y, x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (y, x, w))
    dummy = draws[:128]
    qx, tx, qw, tw, peaks = _dual_peaks_fake(y, dummy, dummy)
    partial = peaks.new_empty(2 * (m * n // 4096))
    launch(
        DualGradient(True, False), m, n, y, dummy, dummy, qx, tx, qw, tw, partial, peaks
    )
    _, ax, _, aw, fx, fw, *extra = _axes_fake(y, draws, sources)
    rounding = RoundBoth(
        *(Nearest("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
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
        dummy,
        dummy,
        ax,
        aw,
        fx,
        fw,
    )
    return [qx, ax, qw, aw, fx, fw, *extra]


_nearest.register_fake(_axes_fake)


class Probe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, fit, nearest, reserve):
        ctx.save_for_backward(x, w)
        ctx.nearest = nearest
        ctx.reserve = reserve
        qx, ax, qw, aw, f = (
            _refit(x, w)
            if fit
            else _pack_pair(x, w, x.new_empty(0, dtype=torch.float32), True)
        )
        return _gemm(
            qx, qw, ax, aw, f, "projection_wide" if w.shape[0] == 1536 else "plain"
        )

    @staticmethod
    def backward(ctx, y):
        x, w = ctx.saved_tensors
        if ctx.reserve or not ctx.nearest:
            u = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)[
                256:
            ]
        else:
            u = y.new_empty(128, dtype=torch.float32)
        op = _nearest if ctx.nearest else _direct_axes
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = op(y.contiguous(), u, [x, w])
        dx, dw = _direct_products(
            [qx, wt, ax, wa, fx],
            [qw, xt, aw, xa, fw],
            "plain",
            "64x128" if w.shape[0] == 1536 else "64x64",
            False,
        )
        return dx, dw, None, None, None


def projection(x, w, *, mode, reserve=True, **kwargs):
    assert mode in ("base", "fit", "near", "both")
    assert x.shape[-1] == w.shape[1] == 512 and w.shape[0] in (512, 1536)
    return Probe.apply(
        x.view(-1, 512), w, mode in ("fit", "both"), mode in ("near", "both"), reserve
    ).view(*x.shape[:-1], w.shape[0])
