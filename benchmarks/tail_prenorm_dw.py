"""Regenerate normalized values in registers inside the existing dW operand pack."""

from dataclasses import dataclass, replace

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, cute

from rtx import fp8_bwd
from rtx.experimental_direct_projection import _direct_products
from rtx.experimental_situ_eden import _alloc, _check_buffers, _dual_peaks_fake
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.mxfp8_saved import launch, load_bf4
from rtx.kernels.mxfp8_saved_dw import exchange, put, transpose_tile
from rtx.kernels.mxfp8_vector_quad import VectorQuad
from rtx.kernels.situ_eden import prepare

from . import tail_prenorm as pre


@dataclass(frozen=True)
class MXColumns(VectorQuad):
    # 'early' creates X.T in forward, 'saved' consumes that prepack in backward.
    path: str = "late"

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        size = self.m * self.k
        if cutlass.const_expr(self.path == "saved"):
            size = 0
        if cutlass.const_expr(self.path != "early"):
            size += (self.m + self.k) * self.n
        self.columns(x, *args[:4], args[4:]).launch(
            grid=(size // (1024 * self.groups), 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.jit
    def restore(self, x, g, inv, xt, st, buf, block):
        lane = cute.arch.lane_idx()
        r = cute.arch.warp_idx() * 4 + lane // 8
        c = lane % 8 * 4
        group = block // (self.k // 32) * self.groups
        feature = block % (self.k // 32) * 32
        gain = load_bf4(g, feature + c)
        for i in cutlass.range_constexpr(self.groups):
            row = (group + i) * 32 + r
            v = load_bf4(x, row * self.k + feature + c)
            t = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(4):
                t[j] = Float32(BFloat16((v[j] * inv[row]) * gain[j]))
            put(buf, r, c, t, i)
        cute.arch.sync_threads()
        transpose_tile(buf, xt, st, Int32(0), feature, group, self.m, True, self.groups)

    @cute.kernel
    def columns(self, x, g, inv, xt, st, rest):
        block = cute.arch.block_idx()[0]
        buf = exchange(self.groups)
        if cutlass.const_expr(self.path == "early"):
            self.restore(x, g, inv, xt, st, buf, block)
        else:
            dy, w, y, wt, yt, sy, swt, syt = rest
            a = cutlass.const_expr(self.m * self.n // (1024 * self.groups))
            b = cutlass.const_expr(a + self.n * self.k // (1024 * self.groups))
            if block < a:
                self.tile(dy, yt, syt, y, sy, buf, block, self.m, self.n, True)
            elif block < b:
                self.tile(w, wt, swt, y, sy, buf, block - a, self.n, self.k, False)
            else:
                if cutlass.const_expr(self.path == "late"):
                    self.restore(x, g, inv, xt, st, buf, block - b)


@dataclass(frozen=True)
class NVColumns(RoundAxes):
    path: str

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        blocks = m * k // 2048
        if cutlass.const_expr(self.path == "saved"):
            blocks = Int32(0)
        if cutlass.const_expr(self.path != "early"):
            blocks += (
                self.rounding.op.extra
                + self.rounding.second.extra
                + args[4].shape[0] // 2048
            )
        self.columns(x, args[:4], args[4:], m, k).launch(
            grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.jit
    def restore(self, x, g, inv, xt, st, m, k, b, scratch):
        tid = cute.arch.thread_idx()[0]
        row = b // (k // 64) * 32
        col = b % (k // 64) * 64
        lr = tid // 4
        group = tid % 4
        mask = lr % 8 ^ (lr // 16 * 16) ^ (group // 2 * 8)
        for i in cutlass.range_constexpr(2):
            start = col + 16 * group + 8 * i
            part = pre.Producer.load(self, x, (row + lr) * k + start)
            gain = pre.Producer.load(self, g, start)
            for j in cutlass.range_constexpr(8):
                v = Float32(BFloat16((part[j] * inv[row + lr]) * gain[j]))
                scratch[lr * 64 + ((16 * group + 8 * i + j) ^ mask)] = v
        cute.arch.sync_threads()
        local = tid % 2 * 16
        axis = tid // 2
        t = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(16):
            t[j] = scratch[
                (local + j) * 64 + (axis ^ (j % 8) ^ local ^ (axis // 32 * 8))
            ]
        self.encode(t, xt, st, (col + axis) * m + row + local, m, Float32(1 / 128))

    @cute.kernel
    def columns(self, x, args, rest, m: Int32, k: Int32):
        g, inv, xt, st = args
        block = cute.arch.block_idx()[0]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(2048)
        )
        if cutlass.const_expr(self.path == "early"):
            self.restore(x, g, inv, xt, st, m, k, block, scratch)
        else:
            w, wt, wa, tx, tw, mx, mw, ux, uw, sx, sw, fx, fw = rest
            a = cutlass.const_expr(self.rounding.op.extra)
            b = cutlass.const_expr(a + self.rounding.second.extra)
            c = b + w.shape[0] // 2048
            if block < a:
                self.rounding.emit(tx, mx, ux, sx, fx, block, Float32(1 / 1024), False)
            elif block < b:
                self.rounding.emit(
                    tw, mw, uw, sw, fw, block - a, Float32(1 / 128), True
                )
            elif block < c:
                self.column(
                    w, wt, wa, Float32(1 / 1024), w.shape[0] // k, k, block - b, scratch
                )
            else:
                if cutlass.const_expr(self.path == "late"):
                    self.restore(x, g, inv, xt, st, m, k, block - c, scratch)


def _inputs(x, g, inv):
    _check_sm12x(x.device)
    m, k = x.shape
    if k not in (512, 768, 1024) or m <= 0 or m % 128 or m * k * 3 >= 2**31:
        raise ValueError("Expected aligned QKV")
    _check_buffers(
        x.device,
        [x, g, inv],
        [(x.shape, torch.bfloat16), ((k,), torch.bfloat16), ((m,), torch.float32)],
    )
    if x.data_ptr() % 16 or g.data_ptr() % 16:
        raise ValueError("Expected 16-byte alignment")
    return m, k


@torch.library.custom_op(
    "rtx_experimental::study_qkv_columns", mutates_args=(), device_types="cuda"
)
def _early(
    x: torch.Tensor, g: torch.Tensor, inv: torch.Tensor, mx: bool
) -> list[torch.Tensor]:
    m, k = _inputs(x, g, inv)
    out = _early_fake(x, g, inv, mx)
    op = MXColumns(m, 3 * k, k, path="early") if mx else NVColumns(None, "early")
    launch(op, m, k, x, g, inv, *out)
    return out


@_early.register_fake
def _early_fake(x, g, inv, mx):
    m, k = x.shape
    if mx:
        return [
            x.new_empty((k, m), dtype=torch.float8_e4m3fn),
            pre.fp8._allocate_scales(k, m, "mma128", x.device),
        ]
    return list(_alloc(x, k, m))


def _validate(x, g, inv, w, dy, packed, mx):
    m, k = _inputs(x, g, inv)
    _check_buffers(
        x.device, [w, dy], [((3 * k, k), torch.bfloat16), ((m, 3 * k), torch.bfloat16)]
    )
    if w.data_ptr() % 32 or dy.data_ptr() % 16:
        raise ValueError("Expected aligned QKV matrices")
    if packed:
        spec = (
            [
                ((k, m), torch.float8_e4m3fn),
                ((k // 128, m // 128, 512), torch.float8_e8m0fnu),
            ]
            if mx
            else [((k, m // 2), torch.uint8), ((k, m // 16), torch.float8_e4m3fn)]
        )
        _check_buffers(x.device, packed, spec)
        if any(t.data_ptr() % 16 for t in packed):
            raise ValueError("Unaligned saved QKV operand")
    return m, k


@torch.library.custom_op(
    "rtx_experimental::study_qkv_mx_grad", mutates_args=(), device_types="cuda"
)
def _mx_grad(
    x: torch.Tensor,
    g: torch.Tensor,
    inv: torch.Tensor,
    w: torch.Tensor,
    dy: torch.Tensor,
    packed: list[torch.Tensor],
) -> torch.Tensor:
    m, k = _validate(x, g, inv, w, dy, packed, True)
    n = 3 * k
    runner = fp8_bwd._bwd_runner_for_shape(
        pre.fp8.MXFP8Problem(m, n, k), pre.config("mx", 1, m, k), x.device
    )
    op = MXColumns(m, n, k, path="saved" if packed else "late")
    if packed:
        runner = replace(
            runner, dw=replace(runner.dw, quantized_b=packed[0], scales_b=packed[1])
        )

    def quant(y, weight, _y, src, yq, wt, yt, xt, sy, st, syt, sxt):
        launch(op, m, n, src, g, inv, xt, sxt, y, weight, yq, wt, yt, sy, st, syt)

    out = _mx_fake(x, g, inv, w, dy, packed)
    replace(runner, quad_quant=quant)(dy, x, w, out[:m], out[m:])
    return out


@_mx_grad.register_fake
def _mx_fake(x, g, inv, w, dy, packed):
    return x.new_empty((x.shape[0] + w.shape[0], x.shape[1]))


@torch.library.custom_op(
    "rtx_experimental::study_qkv_nv_axes", mutates_args=(), device_types="cuda"
)
def _nv_axes(
    x: torch.Tensor,
    g: torch.Tensor,
    inv: torch.Tensor,
    w: torch.Tensor,
    dy: torch.Tensor,
    packed: list[torch.Tensor],
    u: torch.Tensor,
) -> list[torch.Tensor]:
    m, k = _validate(x, g, inv, w, dy, packed, False)
    n = 3 * k
    _check_buffers(x.device, [u], [((m * n // 8,), torch.float32)])
    if u.data_ptr() % 16:
        raise ValueError("Expected aligned stochastic draws")
    dummy = u[:128]
    qx, tx, qw, tw, peaks = _dual_peaks_fake(dy, dummy, dummy)
    partial = peaks.new_empty(2 * (m * n // 4096))
    launch(
        DualGradient(True, False),
        m,
        n,
        dy,
        dummy,
        dummy,
        qx,
        tx,
        qw,
        tw,
        partial,
        peaks,
    )
    ax = tx.new_empty(tx.shape, dtype=torch.float8_e4m3fn)
    aw = tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn)
    fx, fw = u.new_empty(2), u.new_empty(2)
    wt, wa = _alloc(w, k, n)
    xt, xa = packed or _alloc(x, k, m)
    rounding = RoundBoth(
        *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    )
    op = NVColumns(rounding, "saved" if packed else "late")
    launch(
        op,
        m,
        k,
        x,
        g,
        inv,
        xt,
        xa,
        w,
        wt,
        wa,
        tx,
        tw,
        *peaks.split(1),
        *u.chunk(2),
        ax,
        aw,
        fx,
        fw,
    )
    return [qx, ax, qw, aw, fx, fw, wt, wa] + ([] if packed else [xt, xa])


@_nv_axes.register_fake
def _nv_fake(x, g, inv, w, dy, packed, u):
    return [
        *_alloc(dy, *dy.shape),
        *_alloc(dy, *dy.T.shape),
        u.new_empty(2),
        u.new_empty(2),
        *_alloc(w, *w.T.shape),
    ] + ([] if packed else list(_alloc(x, *x.T.shape)))


@torch.library.custom_op(
    "rtx_experimental::study_qkv_both", mutates_args=(), device_types="cuda"
)
def _both(
    x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, mx: bool
) -> list[torch.Tensor]:
    # Keep the optional token-axis operand in forward. AOT can otherwise
    # defer an independent columns-only operator until the backward.
    out = pre._produce(x, g, w, "mx" if mx else "nv", False)
    return [*out, *_early(x, g, out[1], mx)]


@_both.register_fake
def _both_fake(x, g, w, mx):
    out = pre._buffers(x, g, w, "mx" if mx else "nv", False)
    return [*out, *_early_fake(x, g, out[1], mx)]


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, spec, mx, early):
        ctx.spec, ctx.mx = spec, mx
        out = (
            _both(x, g, w, mx)
            if early
            else pre._produce(x, g, w, "mx" if mx else "nv", False)
        )
        _, inv, q, s, qw, sw, f, *packed = out
        ctx.save_for_backward(x, g, inv, w, *packed)
        return pre._mx(q, s, w, spec) if mx else pre._gemm(q, qw, s, sw, f, spec[0])

    @staticmethod
    def backward(ctx, dy):
        x, g, inv, w, *packed = ctx.saved_tensors
        dy = dy.contiguous()
        if ctx.mx:
            result = _mx_grad(x, g, inv, w, dy, packed)
            dz, dw = result.split([x.shape[0], w.shape[0]])
        else:
            draws = torch.rand(
                dy.numel() // 8 + 256, device=dy.device, dtype=torch.float32
            )
            # For D512 the standalone transpose measured faster than
            # combining the restore with gradient scale rounding.
            if not packed and x.shape[1] == 512:
                packed = _early(x, g, inv, False)
            qx, ax, qw, aw, fx, fw, wt, wa, *extra = _nv_axes(
                x, g, inv, w, dy, packed, draws[256:]
            )
            xt, xa = packed or extra
            _, dx_tile, dw_tile, order = ctx.spec
            dz, dw = _direct_products(
                [qx, wt, ax, wa, fx],
                [qw, xt, aw, xa, fw],
                dx_tile,
                dw_tile,
                order == "dx_first",
            )
        dx, dg = pre.norm_grad(dz, x, g, inv)
        return dx, dg, dw, None, None, None


def project(x, g, w, spec, early=False):
    mx = spec == 1
    if not mx and spec[-1] not in ("dx_first", "dw_first"):
        raise ValueError("Expected parallel NV or MX1")
    y = _Projection.apply(x.view(-1, x.shape[-1]), g, w, spec, mx, early)
    return y.view(*x.shape[:-1], w.shape[0])
