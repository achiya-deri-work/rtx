"""Study only. Emit two independently quantized axes from one BF16 read.

X[M,D] and W[N,D] -> row payloads for forward, columns for dW and dX.
Lane t -> row t//8, 16 columns at 16*(t%8), one E4M3 scale.
Shared 32x128 FP32 -> CTA barrier -> lane pair per column -> last read.
No scratch reuse. Only the two transposed layouts survive autograd.
"""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.experimental_situ_eden import _alloc, _dual_peaks_fake, _mm, _product
from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import Codec, Prepare, prepare


@dataclass(frozen=True)
class SaveBoth(Codec):
    rotated: bool
    extra_grid: bool
    cheap: bool
    rotation_size = 16
    vpl = 16
    ptx_pairs = False

    @cute.jit
    def wide_candidate(self, t, scale):
        # Same pair accumulation and final addition as PairPack's two lanes.
        a, b = cute.make_rmem_tensor(8, Float32), cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(8):
            a[j], b[j] = t[j], t[j + 8]
        ea, qa = self._local_candidate(a, scale)
        eb, qb = self._local_candidate(b, scale)
        return ea + eb, (qa, qb)

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, m, k).launch(
            grid=((x.shape[0] + args[0].shape[0]) // 4096, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def encode(self, t, q, s, at, width, outer, backward: cutlass.Constexpr):
        peak = Int32(0)
        for i in cutlass.range_constexpr(16):
            peak = cutlass.max(peak, t[i].bitcast(Int32) & 0x7FFFFFFF)
        h = peak.bitcast(Float32) / outer
        scale = self._e4m3_scale(h / Float32(6))
        err, words = self.wide_candidate(t, scale.to(Float32) * outer)
        a, b = words[0], words[1]
        if cutlass.const_expr(not backward or not self.cheap):
            for j in cutlass.range_constexpr(
                2 if self.extra_grid and not backward else 1
            ):
                alt = self._e4m3_scale(h / Float32(4 if j == 0 else 6.75))
                loss, tmp = self.wide_candidate(t, alt.to(Float32) * outer)
                if loss < err:
                    err, scale, a, b = loss, alt, tmp[0], tmp[1]
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + at // 2, a, b],
        )
        s[self.scale_offset(at, width)] = scale.bitcast(Uint8)

    @cute.jit
    def tile(self, x, q, s, qt, st, signs, outer, m, k, block, scratch):
        tid = cute.arch.thread_idx()[0]
        row = block // (k // 128) * 32
        col = block % (k // 128) * 128
        lr = tid // 8
        at = (row + lr) * k + col + tid % 8 * 16
        t = cute.make_rmem_tensor(16, Float32)
        words = nvvm.inline_ptx_hl(
            "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
            write_only_types=[Uint32] * 8,
            read_only_args=[x.iterator + at],
        )
        for j in cutlass.range_constexpr(8):
            t[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            t[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
        sign = Float32(1)
        if cutlass.const_expr(self.rotated):  # noqa: SIM102
            if signs[(row + lr) % 128] < Float32(0.5):
                sign = Float32(-1)
        for j in cutlass.range_constexpr(16):
            sc = (j * 8 + tid % 8) ^ ((lr % 4) * 8) ^ ((lr // 16) * 16)
            scratch[lr, sc] = t[j] * sign
        self.encode(t, q, s, at, k, outer, False)
        cute.arch.sync_threads()
        axis = tid // 2
        column = col + (axis % 8) * 16 + axis // 8
        local = tid % 2 * 16
        for j in cutlass.range_constexpr(16):
            t[j] = scratch[local + j, axis ^ ((j % 4) * 8) ^ local]
        if cutlass.const_expr(self.rotated):
            self.wide_rotate(t, signs, presigned=True)
        self.encode(t, qt, st, column * m + row + local, m, outer, True)

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        w, sx, sw, qx, ax, qw, aw, xt, xa, wt, wa, f = args
        block = cute.arch.block_idx()[0]
        split = m * k // 4096
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((32, 128), stride=(128, 1))
        )
        if (block == 0) & (cute.arch.thread_idx()[0] == 0):
            f[0], f[1] = Float32(1 / 128), Float32(1 / 1024)
        if block < split:
            self.tile(x, qx, ax, xt, xa, sw, Float32(1 / 128), m, k, block, scratch)
        else:
            self.tile(
                w,
                qw,
                aw,
                wt,
                wa,
                sx,
                Float32(1 / 1024),
                w.shape[0] // k,
                k,
                block - split,
                scratch,
            )


@dataclass(frozen=True)
class RoundBoth:
    op: Prepare
    second: Prepare

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(self.op.extra + self.second.extra, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def emit(self, t, peak, u, s, f, block, outer, other: cutlass.Constexpr):
        idx = block * 128 + cute.arch.thread_idx()[0]
        scale = self.op.rounder.tensor_scale(peak)
        if idx == 0:
            f[0], f[1] = scale, outer
        if cutlass.const_expr(other):
            self.second.round4(t, scale, u, s, idx)
        else:
            self.op.round4(t, scale, u, s, idx)

    @cute.kernel
    def kernel(self, x, args):
        w, mx, mw, ux, uw, sx, sw, fx, fw = args
        block = cute.arch.block_idx()[0]
        if block < self.op.extra:
            self.emit(x, mx, ux, sx, fx, block, Float32(1 / 1024), False)
        else:
            self.emit(w, mw, uw, sw, fw, block - self.op.extra, Float32(1 / 128), True)


@torch.library.custom_op("rtx_study::save_axes", mutates_args=(), device_types="cuda")
def pack(
    x: torch.Tensor,
    w: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    rotate: bool,
    extra: bool,
    cheap: bool,
) -> list[torch.Tensor]:
    from rtx.fp4 import _check_sm12x

    _check_sm12x(x.device)
    if (
        any(
            t.ndim != 2
            or t.dtype != torch.bfloat16
            or t.device != x.device
            or not t.is_contiguous()
            or t.numel() >= 2**31
            or any(v <= 0 or v % 128 for v in t.shape)
            for t in (x, w)
        )
        or x.shape[1] != w.shape[1]
    ):
        raise ValueError("Expected aligned BF16 matrices")
    if any(
        t.device != x.device
        or t.dtype != torch.float32
        or t.shape != (128,)
        or not t.is_contiguous()
        for t in (sx, sw)
    ):
        raise ValueError("Expected 128 sign draws per axis")
    out = pack_fake(x, w, sx, sw, rotate, extra, cheap)
    x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in (x, w))
    launch(SaveBoth(rotate, extra, cheap), *x.shape, x, w, sx, sw, *out)
    return out


@pack.register_fake
def pack_fake(x, w, sx, sw, rotate, extra, cheap):
    return [
        *_alloc(x, *x.shape),
        *_alloc(w, *w.shape),
        *_alloc(x, *x.T.shape),
        *_alloc(w, *w.T.shape),
        sx.new_empty(2),
    ]


@torch.library.custom_op("rtx_study::save_grad", mutates_args=(), device_types="cuda")
def grad(
    y: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor, u: torch.Tensor, rotate: bool
) -> list[torch.Tensor]:
    from rtx.experimental_situ_eden import _aligned, _check_buffers

    m, n = y.shape
    _aligned(m, n)
    _check_buffers(
        y.device,
        [y, sx, sw, u],
        [
            (y.shape, torch.bfloat16),
            ((128,), torch.float32),
            ((128,), torch.float32),
            ((m * n // 8,), torch.float32),
        ],
    )
    qx, tx, qw, tw, peaks = _dual_peaks_fake(y, sx, sw)
    partial = peaks.new_empty(2 * (m * n // 4096))
    launch(
        DualGradient(True, rotate),
        m,
        n,
        y if y.data_ptr() % 16 == 0 else y.clone(),
        sx,
        sw,
        qx,
        tx,
        qw,
        tw,
        partial,
        peaks,
    )
    _, ax, _, aw, fx, fw = grad_fake(y, sx, sw, u, rotate)
    op = RoundBoth(
        *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    )
    launch(
        op,
        m,
        n,
        tx,
        tw,
        *peaks.split(1),
        *(u if u.data_ptr() % 16 == 0 else u.clone()).chunk(2),
        ax,
        aw,
        fx,
        fw,
    )
    return [qx, ax, qw, aw, fx, fw]


@grad.register_fake
def grad_fake(y, sx, sw, u, rotate):
    return [
        *_alloc(y, *y.shape),
        *_alloc(y, *y.T.shape),
        sx.new_empty(2),
        sw.new_empty(2),
    ]


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, rotate, extra, cheap, k128, tile):
        ctx.rotate, ctx.k128, ctx.tile = rotate, k128, tile
        signs = (
            torch.rand(256, device=x.device, dtype=torch.float32)
            if rotate
            else x.new_empty(256, dtype=torch.float32)
        )
        sx, sw = signs.chunk(2)
        qx, ax, qw, aw, xt, xa, wt, wa, f = pack(x, w, sx, sw, rotate, extra, cheap)
        ctx.save_for_backward(xt, xa, wt, wa, signs)
        return _mm((qx, ax), (qw, aw), 16, k128=k128, factors=f)[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, y):
        xt, xa, wt, wa, signs = ctx.saved_tensors
        # Keep scale rounding stochastic even in the rotation-free arm.
        u = torch.rand(
            y.numel() // 8 + (0 if ctx.rotate else 256),
            device=y.device,
            dtype=torch.float32,
        )
        qx, ax, qw, aw, fx, fw = grad(
            y.contiguous(), *signs.chunk(2), u[-(y.numel() // 8) :], ctx.rotate
        )
        dx = _product(qx, wt, ax, wa, fx, [], "plain", 16, ctx.k128)[0]
        dw = _product(
            qw, xt, aw, xa, fw, [], ctx.tile or "plain", 16, ctx.k128 and not ctx.tile
        )[0]
        return dx, dw, None, None, None, None, None


def project(
    x, w, *, rotate=False, extra=False, cheap=False, k128=True, dw_tile="64x128"
):
    return Projection.apply(
        x.view(-1, x.shape[-1]), w, rotate, extra, cheap, k128, dw_tile
    ).view(*x.shape[:-1], w.shape[0])
