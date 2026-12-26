"""CuTe study of NVFP4 forward packing and transposed MXFP8 from one BF16 source."""

from dataclasses import dataclass

import cutlass
from cutlass import Float8E4M3FN, Float32, Int16, Int32, Uint8, Uint16, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_moe_saved import checked_token
from rtx.kernels.mxfp8_saved import launch, load_bf4
from rtx.kernels.mxfp8_saved_dw import exchange, put, transpose_tile


@dataclass(frozen=True)
class BiQuant:
    e: int
    groups: int
    tokens: int = 0
    rows: int = 0

    @cute.jit
    def __call__(self, src, args, c: Int32, d: Int32, stream):
        grid = (d // 32, c // (32 * self.groups), self.e)
        if cutlass.const_expr(self.tokens != 0):
            grid = (d // 32 * (self.rows // (32 * self.groups)), self.e, c // self.rows)
        self.kernel(src, args, c, d).launch(grid=grid, block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, src, args, c: Int32, d: Int32):
        scale, q, s, xt, sxt = args[:5]
        tile, block, ex = cute.arch.block_idx()
        group = block * self.groups
        if cutlass.const_expr(self.tokens != 0):
            ids, inv, index = args[5:]
            linear, ex, panel = cute.arch.block_idx()
            tile = linear % (d // 32)
            group = panel * (self.rows // 32) + (linear // (d // 32)) * self.groups
        lane = cute.arch.lane_idx()
        r = cute.arch.warp_idx() * 4 + lane // 8
        col = lane % 8 * 4
        buf = exchange(self.groups)
        outer = scale[0]
        for g in cutlass.range_constexpr(self.groups):
            slot = ex * c + (group + g) * 32 + r
            t = slot
            if cutlass.const_expr(self.tokens != 0):
                t = checked_token(ids, inv, slot, self.tokens, 4)
                if tile == 0 and col == 0:
                    index[slot] = t
            vals = cute.make_rmem_tensor(4, Float32)
            vals.fill(0.0)
            if t >= 0:
                v = load_bf4(src, t * d + tile * 32 + col)
                for j in cutlass.range_constexpr(4):
                    vals[j] = v[j]
            put(buf, r, col, vals, g)
            peak = Int32(0)
            for j in cutlass.range_constexpr(4):
                peak = cutlass.max(peak, vals[j].bitcast(Int32) & 0x7FFFFFFF)
            for j in cutlass.range_constexpr(2):
                peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1 << j))
            raw = peak.bitcast(Float32) / (Float32(6.0) * outer)
            raw = cute.arch.fmin(
                cute.arch.fmax(raw, 0.015625, nan=True), 448.0, nan=True
            )
            scale8 = nvvm.inline_ptx_hl(
                "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r0};",
                write_only_types=[Int16],
                read_only_args=[raw],
            )
            sc = Uint8(scale8 & Int16(255))
            inv_scale = (Float32(1.0) / outer) / Float32(sc.bitcast(Float8E4M3FN))
            bits = Uint16(0)
            for j in cutlass.range_constexpr(2):
                pair = nvvm.inline_ptx_hl(
                    "{.reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, {$r1}, {$r0}; mov.b16 {$w0}, {b, 0};}",
                    write_only_types=[Int16],
                    read_only_args=[
                        vals[j * 2] * inv_scale,
                        vals[j * 2 + 1] * inv_scale,
                    ],
                )
                bits |= Uint16(pair) << (j * 8)
            nvvm.inline_ptx_hl(
                "st.global.u16 [{$r0}], {$r1};",
                read_only_args=[
                    q.iterator + (slot * d + tile * 32 + col) // 2,
                    Uint16(bits),
                ],
            )
            if col % 16 == 0:
                b = tile * 2 + col // 16
                off = (
                    (slot // 128 * (d // 128) + b // 8) * 1024
                    + (slot % 32) * 16
                    + ((slot // 32) % 4) * 4
                    + b % 4
                    + ((b // 4) % 2) * 512
                )
                s[off] = sc
        cute.arch.sync_threads()
        transpose_tile(
            buf, xt, sxt, ex * c * d, tile * 32, group, c, False, self.groups
        )


def pack(x, scale, outputs):
    e, c, d = x.shape
    launch(BiQuant(e, 2), c, d, x, scale, *outputs)
