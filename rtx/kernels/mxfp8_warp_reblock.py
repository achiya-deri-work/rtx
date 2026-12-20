"""SM120 warp transpose for saved MXFP8 dW operands. One warp owns 32 tokens."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mxfp8_saved import scale_for


@dataclass(frozen=True)
class WarpReblock:
    native: bool
    outputs: int
    experts: int = 1
    warps: int = 4
    normalized: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, h: Int32, stream):
        capacity = cute.ceil_div(m, 128) * 128 if cutlass.const_expr(self.native) else m
        tiles = (h + self.outputs) // 32
        groups = capacity // 32
        self.kernel((x, *args), m, h, capacity, tiles, groups).launch(
            grid=(cute.ceil_div(tiles * groups, self.warps), self.experts, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, args, m, h, capacity, tiles, groups):
        block, expert, _ = cute.arch.block_idx()
        task = block * self.warps + cute.arch.warp_idx()
        if task < tiles * groups:
            feature, group = task % tiles * 32, task // tiles
            if cutlass.const_expr(self.normalized):
                x, w, inv, q, s, b, sb = args
                self.operand(
                    x,
                    (w, inv, q, s),
                    b,
                    sb,
                    Int64(0),
                    feature,
                    group,
                    m,
                    h,
                    capacity,
                    True,
                )
            elif cutlass.const_expr(self.outputs > 0):
                dy, p, s, a, b, sa, sb = args
                if feature < self.outputs:
                    self.operand(
                        dy,
                        s,
                        a,
                        sa,
                        Int64(0),
                        feature,
                        group,
                        m,
                        Int32(self.outputs),
                        capacity,
                        True,
                    )
                else:
                    self.operand(
                        p,
                        s,
                        b,
                        sb,
                        Int64(0),
                        feature - self.outputs,
                        group,
                        m,
                        h,
                        capacity,
                        False,
                    )
            else:
                p, s, b, sb = args
                self.operand(
                    p,
                    s,
                    b,
                    sb,
                    Int64(expert) * m * h,
                    feature,
                    group,
                    m,
                    h,
                    capacity,
                    False,
                )

    @cute.jit
    def normalize_row(self, data, aux, row, col, idx, t):
        # Four lanes own 32 features. Round once to BF16, then use the
        # same registers for row packing and the token-axis transpose.
        w, inv, q, s = aux
        r = inv[row]
        peak = Int32(0)
        vals = cute.make_rmem_tensor((8,), Float32)
        for j in cutlass.range_constexpr(4):
            bits = Uint32(0)
            for part in cutlass.range_constexpr(2):
                offset = j * 2 + part
                x = Float32(Uint16(data[j] >> (part * 16)).bitcast(BFloat16))
                z = BFloat16((x * r) * w[col + offset])
                vals[offset] = Float32(z)
                bits |= Uint32(z.bitcast(Uint16)) << (part * 16)
                peak = cutlass.max(peak, vals[offset].bitcast(Int32) & 0x7FFFFFFF)
            data[j] = bits.bitcast(Int32)
        for axis in cutlass.range_constexpr(2):
            peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1 << axis))
        factor, code = scale_for(peak, 0)
        packed = cute.make_rmem_tensor((2,), Uint32)
        packed.fill(Uint32(0))
        for j in cutlass.range_constexpr(4):
            pair = nvvm.cvt_f32x2_to_f8x2(
                vals[2 * j + 1] * factor,
                vals[2 * j] * factor,
                cutlass.Float8E4M3FN,
                rnd=nvvm.FPRoundingMode.RN,
                sat=nvvm.SaturationMode.SATFINITE,
            )
            packed[j // 2] |= Uint32(pair.bitcast(Uint16)) << (16 * (j % 2))
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[q.iterator + idx, packed[0], packed[1]],
        )
        if t == 0:
            s[idx // 32] = code

    @cute.jit
    def operand(
        self, p, s, b, sb, base, feature, group, m, h, capacity, bf: cutlass.Constexpr
    ):
        lane = cute.arch.lane_idx()
        r, t = lane // 4, lane % 4
        pairs = cutlass.const_expr(4)
        words = cute.make_rmem_tensor((pairs, 4), Int32)
        # Permute the eight input rows so the four transposed pairs in each
        # lane are adjacent in the output. Padded MMA128 rows contribute zero.
        for j in cutlass.range_constexpr(4):
            row = group * 32 + (r // 2) * 8 + r % 2 + j * 2
            idx = base + Int64(row) * h + feature + t * (pairs * 2)
            data = cute.make_rmem_tensor((pairs,), Int32)
            data.fill(Int32(0))
            if row < m:
                if cutlass.const_expr(bf):
                    data[0], data[1], data[2], data[3] = nvvm.inline_ptx_hl(
                        "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                        write_only_types=[Int32] * 4,
                        read_only_args=[p.iterator + idx],
                    )
                    if cutlass.const_expr(self.normalized):
                        self.normalize_row(data, s, row, feature + t * 8, idx, t)
                else:
                    raw = cute.make_rmem_tensor((pairs // 2,), Int32)
                    raw[0], raw[1] = nvvm.inline_ptx_hl(
                        "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
                        write_only_types=[Int32, Int32],
                        read_only_args=[p.iterator + idx],
                    )
                    code = Int32(s[idx // 32])
                    # E8M0 code zero denotes 2**-127. Code 255 is NaN.
                    scale = code << 7
                    if code == 0:
                        scale = Int32(64)
                    if code == 255:
                        scale = Int32(0x7FC0)
                    factor = scale | (scale << 16)
                    for part in cutlass.range_constexpr(pairs):
                        bits = nvvm.cvt_e4m3x2_word_to_bf16x2(
                            raw[part // 2], 16 * (part % 2)
                        )
                        data[part] = nvvm.mul_bf16x2(bits, factor)
            for part in cutlass.range_constexpr(pairs):
                words[part, j] = cute.arch.movmatrix_trans(data[part])

        for part in cutlass.range_constexpr(pairs):
            col = feature + (r // 2) * (pairs * 2) + r % 2 + part * 2
            peak = Int32(0)
            for j in cutlass.range_constexpr(4):
                v = words[part, j]
                peak = cutlass.max(peak, cutlass.max(v & 32767, (v >> 16) & 32767))
            for delta in cutlass.range_constexpr(2):
                peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1 << delta))
            inv, code = scale_for(peak << 16, 0)
            dst = base + Int64(col) * capacity + group * 32 + t * 8
            packed = cute.make_rmem_tensor((2,), Uint32)
            packed.fill(Uint32(0))
            for j in cutlass.range_constexpr(4):
                a = Float32(Uint16(words[part, j]).bitcast(BFloat16))
                z = Float32(Uint16(words[part, j] >> 16).bitcast(BFloat16))
                pair = nvvm.cvt_f32x2_to_f8x2(
                    z * inv,
                    a * inv,
                    cutlass.Float8E4M3FN,
                    rnd=nvvm.FPRoundingMode.RN,
                    sat=nvvm.SaturationMode.SATFINITE,
                )
                packed[j // 2] |= Uint32(pair.bitcast(Uint16)) << (16 * (j % 2))
            nvvm.inline_ptx_hl(
                "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[b.iterator + dst, packed[0], packed[1]],
            )
            if t == 0:
                addr = col * (capacity // 32) + group
                if cutlass.const_expr(self.native):
                    addr = (
                        (col // 128) * (capacity // 128) * 512
                        + col % 32 * 16
                        + col // 32 % 4 * 4
                        + group // 4 * 512
                        + group % 4
                    )
                sb[base // 32 + addr] = Uint8(code)
