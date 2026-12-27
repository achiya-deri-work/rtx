"""Split-half BF16 QK prologue and inverse with two-axis NVFP4 gradient encoding."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, cute

from .eden_dual_gradient import DualGradient
from .expert_adamw import read_f4, write_f4
from .mx_attention_cute import _sum
from .mxfp8_saved import load_bf4, store_bf4
from .situ_eden_peaks import GradientPeaks, _warp_max


@dataclass(frozen=True)
class Pack(DualGradient):
    heads: int = 8
    rows: int = 16
    tiles: int = 1
    zero_safe: bool = False
    vector: bool = False
    unroll: int = 1
    stripe: int = 1
    eps: float = 1e-6

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        # Process V separately so each CTA has the same number of rounds.
        self.qk(x, args, m).launch(
            grid=(m * self.heads // (8 * self.rows * self.tiles), 1, 1),
            block=(128 * self.tiles, 1, 1),
            stream=stream,
        )
        self.value(args, m).launch(grid=(m * self.heads // 64, 1, 1), block=(256, 1, 1), stream=stream)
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
        row_group = block // (2 * self.heads * self.stripe) * self.stripe + block % self.stripe
        first = row_group * (16 * self.tiles)
        side = head // self.heads
        h = head % self.heads
        col = lane * 4
        g = read_f4(w, head * 64 + col)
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
                angle = tok * 32 + col % 32
                a = load_bf4(x, offset)
                ss = Float32(0)
                for l in cutlass.range_constexpr(4):
                    ss += a[l] * a[l]
                inv = cute.math.rsqrt(_sum(ss, 16) * (1.0 / 64.0) + self.eps, fastmath=True)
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
                for l in cutlass.range_constexpr(4):
                    other = cute.arch.shuffle_sync_bfly(grad[l], 8)
                    sine = sin[angle + l] if lane < 8 else -sin[angle + l]
                    vec[l] = grad[l] * cos[angle + l] + other * sine
                dot = Float32(0)
                for l in cutlass.range_constexpr(4):
                    u[l] = a[l] * inv
                    y = vec[l]
                    accum[4 * j + l] += y * u[l]
                    vec[l] = y * g[l]
                    dot += u[l] * vec[l]
                avg = _sum(dot, 16) * (1.0 / 64.0)
                for l in cutlass.range_constexpr(4):
                    tmp[self.at(lr, col + l)] = Float32(BFloat16(inv * (vec[l] - u[l] * avg)))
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
                value = self.wide_eden(t, w, qx, tx, at, rotate=False)
                peak = cutlass.max(peak, value)
            else:
                at = (head * 64 + axis) * m + start + 16 * group
                peak = cutlass.max(peak, self.wide_eden(t, w, qw, tw, at, rotate=False))
        for j in cutlass.range_constexpr(2):
            dest = ((first + tid // 16 + (8 * self.tiles) * j) * self.heads + h) * 128 + side * 64 + col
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
                tid // self.tiles * (m * self.heads // (8 * self.rows) + m * self.heads // 64)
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
        tmp = cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout(4096))
        for j in cutlass.range_constexpr(4):
            a = load_bf4(v, at + 4 * j)
            for l in cutlass.range_constexpr(4):
                t[4 * j + l] = a[l]
        for j in cutlass.range_constexpr(16):
            tmp[lr * 128 + ((j * 8 + tid % 8) ^ ((lr % 4) * 8) ^ ((lr // 16) * 16))] = t[j]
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
        pw = self.wide_eden(t, w, qw, tw, (column + 128 * self.heads) * m + row + local, rotate=False)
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


@dataclass(frozen=True)
class Rotate:
    heads: int
    eps: float

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.run(x, args).launch(grid=(m * self.heads // 8, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def run(self, x, args):
        w, c, s, q, k = args
        tid = cute.arch.thread_idx()[0]
        i = cute.arch.block_idx()[0] * 16 + tid // 16
        token = i // (2 * self.heads)
        head = i % (2 * self.heads)
        lane = tid % 16
        col = lane * 4
        angle = token * 32 + col % 32
        a = load_bf4(x, token * 192 * self.heads + head * 64 + col)
        g = read_f4(w, head * 64 + col)
        ss = Float32(0)
        for j in cutlass.range_constexpr(4):
            ss += a[j] * a[j]
        inv = cute.math.rsqrt(_sum(ss, 16) * (1.0 / 64.0) + self.eps, fastmath=True)
        out = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            v = a[j] * inv * g[j]
            other = cute.arch.shuffle_sync_bfly(v, 8)
            sine = -s[angle + j] if lane < 8 else s[angle + j]
            out[j] = v * c[angle + j] + other * sine
        at = token * 64 * self.heads + head % self.heads * 64 + col
        if head < self.heads:
            store_bf4(q, at, out)
        else:
            store_bf4(k, at, out)
