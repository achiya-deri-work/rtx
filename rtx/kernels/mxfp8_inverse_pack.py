"""D768 MHA64 inverse RoPE and QK RMSNorm directly into the QKV GEMM operands."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mx_attention_cute import _exp, _sum
from .mxfp8_saved import quantize
from .mxfp8_saved_dw import exchange, transpose_tile


@cute.jit
def finish(g, w, n, m):
    # Match the original inverse kernel's BF16 boundary. Explicitly
    # round the projection correction before folding the affine FMA.
    a = nvvm.inline_ptx_hl(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32],
        read_only_args=[n, m],
    )
    return nvvm.inline_ptx_hl(
        "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Float32],
        read_only_args=[g, w, -a],
    )


@dataclass(frozen=True)
class InverseQKVPack:
    """One CTA per 32 tokens and head. Only fixed Q/K affine and gain."""

    sequence_panel: bool = False

    @cute.jit
    def __call__(self, q, args, t: Int32, d: Int32, stream):
        grid = (36, t // 32, 1)
        if cutlass.const_expr(self.sequence_panel):
            grid = (36 * 16, t // 512, 1)
        self.kernel(q, args, t).launch(grid=grid, block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, dq, args, t: Int32):
        dkv, w, gain, sin, cos, q, qs, qr, k, ks, kr, y, sy, yt, syt = args
        h, group, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.sequence_panel):
            # Adjacent CTAs write consecutive token groups of the transposed
            # operand. Interleave the Q, K and lighter V work within each head.
            group = group * 16 + h % 16
            head = h // 16
            h = (head % 3) * 12 + head // 3
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        ys = exchange(1)
        zs = exchange(1)
        for i in cutlass.range(4, unroll=4 if self.sequence_panel else 1):
            r = warp + 8 * i
            token = group * 32 + r
            src = (token * 12 + h % 12) * 64 + lane
            dst = (token * 36 + h) * 64 + lane
            a = Float32(0.0)
            z = Float32(0.0)
            if h < 24:
                u = Float32(0.0)
                v = Float32(0.0)
                low = Float32(0.0)
                high = Float32(0.0)
                inv = Float32(0.0)
                pos = token * 32 + lane
                sn = sin[pos]
                cs = cos[pos]
                det = cs * cs + sn * sn
                if h < 12:
                    u = Float32(BFloat16(dq[src]))
                    v = Float32(BFloat16(dq[src + 32]))
                    low = Float32(q[src].bitcast(Float8E4M3FN)) * (
                        Int32(qs[src // 32]) << 23
                    ).bitcast(Float32)
                    high = Float32(q[src + 32].bitcast(Float8E4M3FN)) * (
                        Int32(qs[src // 32 + 1]) << 23
                    ).bitcast(Float32)
                    inv = qr[src // 64]
                else:
                    u = Float32(dkv[dst])
                    v = Float32(dkv[dst + 32])
                    low = Float32(k[src].bitcast(Float8E4M3FN)) * (
                        Int32(ks[src // 32]) << 23
                    ).bitcast(Float32)
                    high = Float32(k[src + 32].bitcast(Float8E4M3FN)) * (
                        Int32(ks[src // 32 + 1]) << 23
                    ).bitcast(Float32)
                    inv = kr[src // 64]
                scale = Float32(1.0)
                if h < 12:
                    scale = _exp(gain[h])
                left = w[h // 12 * 64 + lane] * scale
                right = w[h // 12 * 64 + lane + 32] * scale
                if not (det > 0.0) or left == 0.0 or right == 0.0:
                    nvvm.inline_ptx_hl("trap;")
                mean = _sum(u * low + v * high, 32) * (1.0 / 64)
                a = Float32(
                    BFloat16(
                        finish(
                            u * cs + v * sn,
                            left,
                            (low * cs + high * sn) / det / left,
                            mean,
                        )
                        * inv
                    )
                )
                z = Float32(
                    BFloat16(
                        finish(
                            v * cs - u * sn,
                            right,
                            (high * cs - low * sn) / det / right,
                            mean,
                        )
                        * inv
                    )
                )
            else:
                a = Float32(dkv[dst])
                z = Float32(dkv[dst + 32])
            # Transpose the BF16-rounded values, before either MXFP8 quantization.
            ys[r * 32 + (lane ^ r)] = a
            zs[r * 32 + (lane ^ r)] = z
            lo, code = quantize(a, 0)
            hi, c2 = quantize(z, 0)
            y[dst] = lo
            y[dst + 32] = hi
            if lane == 0:
                # MMA128 address for the two contiguous head scales.
                addr = (
                    (token // 128) * (2304 * 4)
                    + (token % 32) * 16
                    + token // 32 % 4 * 4
                    + h // 2 * 512
                    + h % 2 * 2
                )
                sy[addr] = code
                sy[addr + 1] = c2
        cute.arch.sync_threads()
        transpose_tile(ys, yt, syt, Int32(0), h * 64, group, t, True, 1)
        transpose_tile(zs, yt, syt, Int32(0), h * 64 + 32, group, t, True, 1)
