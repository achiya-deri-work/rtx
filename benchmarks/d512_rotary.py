"""D64 inverse rotary, QK RMSNorm and paired MS-EDEN code generation."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, cute

from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.eden_dx_fit import _Pair
from rtx.kernels.expert_adamw import write_f4
from rtx.kernels.mx_attention_cute import _sum
from rtx.kernels.mxfp8_saved import launch, load_bf4
from rtx.kernels.situ_eden_peaks import GradientPeaks, _warp_max

from . import tail_fast_rope as rope
from . import tail_prenorm_dw as dw


@dataclass(frozen=True)
class Pack(DualGradient):
    heads: int = 8
    rows: int = 16
    tiles: int = 1
    zero_safe: bool = False
    vector: bool = False
    unroll: int = 1
    stripe: int = 1
    fit_qk: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        # Process V separately so each CTA has the same number of rounds.
        self.qk(x, args, m).launch(
            grid=(m * self.heads // (8 * self.rows * self.tiles), 1, 1),
            block=(128 * self.tiles, 1, 1),
            stream=stream,
        )
        self.value(args, m).launch(
            grid=(m * self.heads // 64, 1, 1), block=(256, 1, 1), stream=stream
        )
        GradientPeaks().finish(
            args[-2],
            args[-1],
            (m * self.heads // (8 * self.rows) + m * self.heads // 64),
        ).launch(grid=(2, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def at(self, r, c):
        # Adjacent 16-token tiles use different high bank bits so lanes
        # writing neighboring dW words can read their columns together.
        return r * 64 + (
            (r // 16 * (32 // self.tiles))
            ^ ((c // 4 + c % 4 * 16) ^ (r % 4) ^ ((r % 2) * 16) ^ ((r // 4 % 2) * 16))
        )

    @cute.kernel
    def qk(self, x, args, m):
        w, cos, sin, q, k, _v, qx, tx, qw, tw, part, peaks, _maximum = args
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        lane = tid % 16
        head = (block // self.stripe) % (2 * self.heads)
        row_group = (
            block // (2 * self.heads * self.stripe) * self.stripe + block % self.stripe
        )
        first = row_group * (16 * self.tiles)
        side = head // self.heads
        h = head % self.heads
        col = lane * 4
        g = load_bf4(w, side * 64 + col)
        accum = cute.make_rmem_tensor(8, Float32)
        accum.fill(0.0)
        tmp = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(1024 * self.tiles)
        )
        peak = Int32(0)
        for i in cutlass.range(self.rows, unroll=self.unroll):
            start = first + i * (m // self.rows)
            for j in cutlass.range_constexpr(2):
                lr = tid // 16 + (8 * self.tiles) * j
                tok = start + lr
                offset = tok * (192 * self.heads) + head * 64 + col
                pos = tok * (64 * self.heads) + h * 64 + col
                angle = tok % 512 * 32 + col // 2
                a = load_bf4(x, offset)
                ss = Float32(0)
                for l in cutlass.range_constexpr(4):
                    ss += a[l] * a[l]
                inv = cute.math.rsqrt(_sum(ss, 16) * (1.0 / 64.0) + 1e-6, fastmath=True)
                grad = cute.make_rmem_tensor(4, Float32)
                if side == 0:
                    z = load_bf4(q, pos)
                    for l in cutlass.range_constexpr(4):
                        grad[l] = z[l]
                else:
                    z = load_bf4(k, pos)
                    for l in cutlass.range_constexpr(4):
                        grad[l] = z[l]
                vec = cute.make_rmem_tensor(4, Float32)
                u = cute.make_rmem_tensor(4, Float32)
                for l in cutlass.range_constexpr(2):
                    c = cos[angle + l]
                    s = -sin[angle + l]
                    vec[2 * l] = grad[2 * l] * c - grad[2 * l + 1] * s
                    vec[2 * l + 1] = grad[2 * l] * s + grad[2 * l + 1] * c
                dot = Float32(0)
                for l in cutlass.range_constexpr(4):
                    u[l] = a[l] * inv
                    y = Float32(BFloat16(vec[l]))
                    accum[4 * j + l] += y * u[l]
                    vec[l] = y * g[l]
                    dot += u[l] * vec[l]
                avg = _sum(dot, 16) * (1.0 / 64.0)
                for l in cutlass.range_constexpr(4):
                    tmp[self.at(lr, col + l)] = Float32(
                        BFloat16(inv * (vec[l] - u[l] * avg))
                    )
            cute.arch.sync_threads()
            t = cute.make_rmem_tensor(16, Float32)
            # Each lane owns 16 BF16-rounded values. Neighboring column
            # lanes encode consecutive groups of tokens for the same channel.
            group = tid % self.tiles
            coord = (tid // self.tiles) % 64
            axis = coord % 16 * 4 + coord // 16
            if tid < 64 * self.tiles:
                r = tid // 4
                c0 = tid % 4 * 16
                for l in cutlass.range_constexpr(16):
                    t[l] = tmp[self.at(r, c0 + l)]
            else:
                for l in cutlass.range_constexpr(16):
                    t[l] = tmp[self.at(16 * group + l, axis)]
            cute.arch.sync_threads()
            if tid < 64 * self.tiles:
                at = (start + tid // 4) * (192 * self.heads) + head * 64 + tid % 4 * 16
                if cutlass.const_expr(self.fit_qk):
                    # Only the Q/K channel-axis encoding uses a two-choice fit.
                    codec = _Pair(True, False)
                    value = codec.wide_eden(t, w, qx, tx, at, rotate=False)
                else:
                    value = self.wide_eden(t, w, qx, tx, at, rotate=False)
                peak = cutlass.max(peak, value)
            else:
                at = (head * 64 + axis) * m + start + 16 * group
                peak = cutlass.max(peak, self.wide_eden(t, w, qw, tw, at, rotate=False))
        for j in cutlass.range_constexpr(2):
            dest = (
                ((first + tid // 16 + (8 * self.tiles) * j) * self.heads + h) * 128
                + side * 64
                + col
            )
            if cutlass.const_expr(self.vector):
                write_f4(
                    part,
                    dest,
                    (
                        accum[4 * j],
                        accum[4 * j + 1],
                        accum[4 * j + 2],
                        accum[4 * j + 3],
                    ),
                )
            else:
                for l in cutlass.range_constexpr(4):
                    part[dest + l] = accum[4 * j + l]
        local = _warp_max(peak)
        if tid % 32 == 0:
            tmp[tid // 32] = local.bitcast(Float32)
        cute.arch.sync_threads()
        if tid < 2 * self.tiles:
            peaks[
                tid
                // self.tiles
                * (m * self.heads // (8 * self.rows) + m * self.heads // 64)
                + block * self.tiles
                + tid % self.tiles
            ] = cutlass.max(tmp[tid * 2], tmp[tid * 2 + 1])

    @cute.kernel
    def value(self, args, m):
        w, _cos, _sin, _q, _k, v, qx, tx, qw, tw, _part, peaks, _maximum = args
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        row = block // (self.heads // 2) * 32
        col = block % (self.heads // 2) * 128
        lr = tid // 8
        at = (row + lr) * (64 * self.heads) + col + tid % 8 * 16
        t = cute.make_rmem_tensor(16, Float32)
        tmp = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(4096)
        )
        for j in cutlass.range_constexpr(4):
            a = load_bf4(v, at + 4 * j)
            for l in cutlass.range_constexpr(4):
                t[4 * j + l] = a[l]
        for j in cutlass.range_constexpr(16):
            tmp[lr * 128 + ((j * 8 + tid % 8) ^ ((lr % 4) * 8) ^ ((lr // 16) * 16))] = (
                t[j]
            )
        px = self.wide_eden(
            t,
            w,
            qx,
            tx,
            (row + lr) * (192 * self.heads) + 128 * self.heads + col + tid % 8 * 16,
            rotate=False,
        )
        cute.arch.sync_threads()
        axis = tid // 2
        local = tid % 2 * 16
        column = col + axis % 8 * 16 + axis // 8
        for j in cutlass.range_constexpr(16):
            t[j] = tmp[(local + j) * 128 + (axis ^ ((j % 4) * 8) ^ local)]
        pw = self.wide_eden(
            t, w, qw, tw, (column + 128 * self.heads) * m + row + local, rotate=False
        )
        cute.arch.sync_threads()
        px, pw = _warp_max(px), _warp_max(pw)
        if tid % 32 == 0:
            tmp[tid // 32] = px.bitcast(Float32)
            tmp[8 + tid // 32] = pw.bitcast(Float32)
        cute.arch.sync_threads()
        if tid < 64:
            side = tid // 32
            high = _warp_max(tmp[side * 8 + tid % 8].bitcast(Int32))
            if tid % 32 == 0:
                peaks[
                    side * (m * self.heads // (8 * self.rows) + m * self.heads // 64)
                    + m * self.heads // (8 * self.rows)
                    + block
                ] = high.bitcast(Float32)


def transform(
    x,
    w,
    c,
    s,
    q,
    k,
    v,
    *,
    rows=16,
    tiles=1,
    zero_safe=False,
    vector=False,
    unroll=1,
    stripe=1,
    fit_qk=False,
):
    b, l, h = rope.check(x, w, c, s, 16)
    m = b * l
    if (
        h not in (8, 12, 16)
        or l != 512
        or rows not in (8, 16)
        or tiles not in (1, 2, 4)
        or unroll not in (1, 2, 4)
        or stripe not in (1, 4, 16)
        or m % (rows * 16 * tiles * stripe)
        or not 0 < m <= 65536
        or any(
            t.shape != (b, l, h, 64)
            or not t.is_contiguous()
            or t.dtype != x.dtype
            or t.device != x.device
            or t.data_ptr() % 8
            for t in (q, k, v)
        )
    ):
        raise ValueError("Expected interleaved D64 with contiguous Q/K/V gradients")
    dummy = c.view(-1)[:128]
    qx, tx, qw, tw, maxima = dw._dual_peaks_fake(x.view(m, 192 * h), dummy, dummy)
    partial = c.new_empty(m * h // rows, 2, 64)
    peaks = c.new_empty(2 * (m * h // (8 * rows) + m * h // 64))
    launch(
        Pack(
            True,
            False,
            heads=h,
            rows=rows,
            tiles=tiles,
            zero_safe=zero_safe,
            vector=vector,
            unroll=unroll,
            stripe=stripe,
            fit_qk=fit_qk,
        ),
        m,
        192 * h,
        x,
        w,
        c,
        s,
        q,
        k,
        v,
        qx,
        tx,
        qw,
        tw,
        partial,
        peaks,
        maxima,
    )
    return qx, tx, qw, tw, maxima, partial


@torch.library.custom_op(
    "rtx_experimental::d512_rotary_pack", mutates_args=(), device_types="cuda"
)
def axes(
    x: torch.Tensor,
    g: torch.Tensor,
    inv: torch.Tensor,
    w: torch.Tensor,
    projected: torch.Tensor,
    weight: torch.Tensor,
    c: torch.Tensor,
    s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u: torch.Tensor,
) -> list[torch.Tensor]:
    m, d = dw._inputs(x, g, inv)
    n = 3 * d
    if d not in (512, 768, 1024) or projected.shape != (m // 512, 512, n) or m % 512:
        raise ValueError("Expected complete D64-head byte batches")
    dw._check_buffers(
        x.device,
        [w, u, projected],
        [
            ((n, d), torch.bfloat16),
            ((m * n // 8,), torch.float32),
            (projected.shape, torch.bfloat16),
        ],
    )
    if w.data_ptr() % 32 or u.data_ptr() % 16:
        raise ValueError("Expected aligned weight and draws")
    qx, tx, qw, tw, peaks, part = transform(
        projected, weight, c, s, q, k, v, rows=16 if d == 512 else 8
    )
    ax = tx.new_empty(tx.shape, dtype=torch.float8_e4m3fn)
    aw = tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn)
    fx, fw = u.new_empty(2), u.new_empty(2)
    wt, wa = dw._alloc(w, d, n)
    rounding = dw.RoundBoth(
        *(dw.prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    )
    # In saved mode the column kernel only reads the weight, draws and
    # scales. X.T was independently packed by the existing RMSNorm path.
    op = dw.NVColumns(rounding, "saved")
    dw.launch(
        op,
        m,
        d,
        x,
        g,
        inv,
        qx,
        ax,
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
    return [qx, ax, qw, aw, fx, fw, wt, wa, part]


@axes.register_fake
def fake_axes(x, g, inv, w, projected, weight, c, s, q, k, v, u):
    return [
        *dw._nv_fake(x, g, inv, w, projected.flatten(0, 1), [x], u),
        c.new_empty((x.numel() // (64 * (16 if x.size(1) == 512 else 8)), 2, 64)),
    ]


class QKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, weight, c, s, spec):
        ctx.spec = spec[:4]
        early = len(spec) == 5 and spec[4]
        _, inv, a, sa, b, sb, f, *saved = (
            dw._both(x, g, w, False) if early else dw.pre._produce(x, g, w, "nv", False)
        )
        proj = dw.pre._gemm(a, b, sa, sb, f, spec[0]).view(-1, 512, w.shape[0])
        ctx.save_for_backward(x, g, inv, w, proj, weight, c, s, *saved)
        q, k = rope.forward(proj, weight, c, s).unbind(0)
        return q, k, proj.view(proj.shape[0], 512, 3, -1, 64)[:, :, 2]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, q, k, v):
        x, g, inv, w, proj, weight, c, s, *saved = ctx.saved_tensors
        draws = torch.rand(
            proj.numel() // 8 + 256, device=x.device, dtype=torch.float32
        )
        xt, xa = saved or dw._early(x, g, inv, False)
        qx, ax, qw, aw, fx, fw, wt, wa, part = axes(
            x,
            g,
            inv,
            w,
            proj,
            weight,
            c,
            s,
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            draws[256:],
        )
        _, dx_tile, dw_tile, order = ctx.spec
        dz, grad = dw._direct_products(
            [qx, wt, ax, wa, fx],
            [qw, xt, aw, xa, fw],
            dx_tile,
            dw_tile,
            order == "dx_first",
        )
        dx, dg = dw.pre.norm_grad(dz, x, g, inv)
        return dx, dg, grad, part.sum(0).to(weight.dtype), None, None, None
