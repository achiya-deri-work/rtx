"""Inverse MXFP8 QK prologue into both direct NVFP4 projection operands.

One warp reconstructs 16 consecutive tokens of a single 64-channel head.
Lane j owns (j, j+32), preserving the BF16 boundaries, butterfly and
parameter accumulation order of Inverse(rows=16). Each warp leaves a
16x64 tile in shared memory. After the barrier the two CTA halves read
16 adjacent channels and 16 adjacent tokens respectively, before the
same EDEN fits as DualGradient. The second barrier releases that tile
for the two peak reductions. V uses the existing independent packer.
"""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mx_attention_cute import _exp, _sum
from .optim_rotary import Pack
from .situ_eden_peaks import GradientPeaks, _warp_max


@dataclass(frozen=True)
class InverseAxes(Pack):
    rows: int = 4
    tiles: int = 2
    unroll: int = 4
    rotated: bool = False
    partials: bool = True

    def __post_init__(self):
        if (
            self.rows != 4
            or self.tiles not in (1, 2, 4)
            or self.unroll not in (1, 2, 4)
            or self.stripe != 1
            or self.heads <= 0
            or self.heads % 2
        ):
            raise ValueError("Invalid inverse packing schedule")

    @cute.jit
    def __call__(self, dq, args, m: Int32, n: Int32, stream):
        count = m * self.heads // (8 * self.rows)
        self.run(dq, args, m).launch(
            grid=(count // self.tiles, 1, 1),
            block=(128 * self.tiles, 1, 1),
            stream=stream,
        )
        self.value(args[:13], m).launch(
            grid=(m * self.heads // 64, 1, 1), block=(256, 1, 1), stream=stream
        )
        GradientPeaks().finish(args[11], args[12], count + m * self.heads // 64).launch(
            grid=(2, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def run(self, dq, args, m):
        (
            w,
            cos,
            sin,
            g,
            dk,
            _dv,
            qx,
            tx,
            qw,
            tw,
            part,
            peaks,
            _maxima,
            q,
            qs,
            k,
            ks,
            qr,
            kr,
        ) = args
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        lane = tid % 32
        head = block % (2 * self.heads)
        group = block // (2 * self.heads)
        first = group * (64 * self.tiles)
        h = head % self.heads
        side = head // self.heads
        gain = Float32(1)
        if head < self.heads:
            gain = _exp(g[h])
        wl = w[side * 64 + lane] * gain
        wh = w[side * 64 + 32 + lane] * gain
        if (wl == 0.0) | (wh == 0.0):
            nvvm.inline_ptx_hl("trap;")
        tmp = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(4096 * self.tiles)
        )
        partial_lo, partial_hi = Float32(0), Float32(0)
        peak = Int32(0)
        start = first
        for j in cutlass.range(16, unroll=self.unroll):
            lr = tid // 32 * 16 + j
            tok = start + lr
            row = tok * self.heads + h
            pos = row * 64 + lane
            sn, cs = sin[tok * 32 + lane], cos[tok * 32 + lane]
            det = cs * cs + sn * sn
            if not (det > 0.0):
                nvvm.inline_ptx_hl("trap;")
            u, v, low, high, inv = (
                Float32(0),
                Float32(0),
                Float32(0),
                Float32(0),
                Float32(0),
            )
            if head < self.heads:
                u = Float32(BFloat16(dq[pos]))
                v = Float32(BFloat16(dq[pos + 32]))
                low = Float32(q[pos].bitcast(cutlass.Float8E4M3FN)) * (
                    Int32(qs[row * 2]) << 23
                ).bitcast(Float32)
                high = Float32(q[pos + 32].bitcast(cutlass.Float8E4M3FN)) * (
                    Int32(qs[row * 2 + 1]) << 23
                ).bitcast(Float32)
                inv = qr[row]
            else:
                u = Float32(dk[pos])
                v = Float32(dk[pos + 32])
                low = Float32(k[pos].bitcast(cutlass.Float8E4M3FN)) * (
                    Int32(ks[row * 2]) << 23
                ).bitcast(Float32)
                high = Float32(k[pos + 32].bitcast(cutlass.Float8E4M3FN)) * (
                    Int32(ks[row * 2 + 1]) << 23
                ).bitcast(Float32)
                inv = kr[row]
            a = u * cs + v * sn
            z = v * cs - u * sn
            lo = (low * cs + high * sn) / det / wl
            hi = (high * cs - low * sn) / det / wh
            partial_lo += a * lo
            partial_hi += z * hi
            mean = _sum(u * low + v * high, 32) * (1.0 / 64.0)
            tmp[self.slot(lr, lane)] = Float32(BFloat16((a * wl - lo * mean) * inv))
            tmp[self.slot(lr, lane + 32)] = Float32(
                BFloat16((z * wh - hi * mean) * inv)
            )
        cute.arch.sync_threads()
        for panel in cutlass.range(4, unroll=1):
            t = cute.make_rmem_tensor(16, Float32)
            local = tid % self.tiles
            axis = tid // self.tiles % 64
            base = panel * 16 * self.tiles
            if tid < 64 * self.tiles:
                for j in cutlass.range_constexpr(16):
                    t[j] = tmp[self.slot(base + tid // 4, tid % 4 * 16 + j)]
            else:
                for j in cutlass.range_constexpr(16):
                    t[j] = tmp[self.slot(base + local * 16 + j, axis)]
            if tid < 64 * self.tiles:
                at = (
                    (start + base + tid // 4) * (192 * self.heads)
                    + head * 64
                    + tid % 4 * 16
                )
                peak = cutlass.max(peak, self.wide_eden(t, w, qx, tx, at, rotate=False))
            else:
                at = (head * 64 + axis) * m + start + base + local * 16
                peak = cutlass.max(peak, self.wide_eden(t, w, qw, tw, at, rotate=False))
        cute.arch.sync_threads()
        dest = ((first // 16 + tid // 32) * 2 * self.heads + head) * 64 + lane
        part[dest] = partial_lo
        part[dest + 32] = partial_hi
        pk = _warp_max(peak)
        if tid % 32 == 0:
            tmp[tid // 32] = pk.bitcast(Float32)
        cute.arch.sync_threads()
        if tid < 2 * self.tiles:
            peaks[
                tid
                // self.tiles
                * (m * self.heads // (8 * self.rows) + m * self.heads // 64)
                + block * self.tiles
                + tid % self.tiles
            ] = cutlass.max(tmp[tid * 2], tmp[tid * 2 + 1])

    @cute.jit
    def slot(self, r, c):
        return 64 * r + (
            (c % 16)
            ^ ((r % 8) * 2)
            ^ ((c // 16) * 16)
            ^ ((r % 2) * 16)
            ^ ((r // 16 % 2) * 8)
        )
