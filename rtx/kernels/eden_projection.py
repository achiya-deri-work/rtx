"""Pack both dynamic BF16 matrices directly into native NVFP4 MMA layouts."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .situ_eden import Codec


@dataclass(frozen=True)
class PairPack(Codec):
    pack_warps = 4
    trigger = False
    width: int
    fixed: bool

    @cute.jit
    def __call__(self, x, args, m: Int32, n: Int32, stream):
        self.kernel(x, args, m).launch(
            grid=((m + n) * (self.width // 128) // (2 * self.pack_warps), 1, 1),
            block=(32 * self.pack_warps, 1, 1),
            stream=stream,
        )

    @cute.jit
    def pack(self, src, q, s, warp, outer, eq=None, gate_rows: cutlass.Constexpr = 0):
        lane = cute.arch.lane_idx()
        k = self.width
        tile = warp // 64
        row = tile // (k // 128) * 128 + warp // 2 % 32 + lane % 16 // 4 * 32
        col = tile % (k // 128) * 128 + warp % 2 * 64 + lane % 4 * 16 + lane // 16 * 8
        source = row
        if cutlass.const_expr(gate_rows > 0):
            source = row // 2 + row % 2 * gate_rows
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[src.iterator + source * k + col],
        )
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            values[2 * j] = Uint16(words[j]).bitcast(BFloat16).to(Float32)
            values[2 * j + 1] = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
        if cutlass.const_expr(eq is not None):
            for j in cutlass.range_constexpr(8):
                values[j] = values[j] / eq[source]
        word, scale = self.encode46(values, outer, False)
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[q.iterator + (row * k + col) // 2, word],
        )
        if lane < 16:
            s[tile * 1024 + warp % 2 * 512 + warp // 2 % 32 * 16 + lane] = scale

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        w, f, qx, sx, qw, sw = args
        if cutlass.const_expr(self.trigger):
            nvvm.griddepcontrol("launch_dependents")
        warp = cute.arch.block_idx()[0] * self.pack_warps + cute.arch.warp_idx()
        split = m * self.width // 256
        if cutlass.const_expr(self.fixed):
            fx, fw = Float32(1 / 128), Float32(1 / 1024)
            if (warp == 0) & (cute.arch.lane_idx() == 0):
                f[0], f[1] = fx, fw
        else:
            fx, fw = f[0], f[1]
        if warp < split:
            self.pack(x, qx, sx, warp, fx)
        else:
            self.pack(w, qw, sw, warp - split, fw)


@dataclass(frozen=True)
class DensePack:
    """Share one grid across X, gate/up and down with current SiTU factors."""

    inputs: PairPack
    down: PairPack
    warps: int
    weights_first: bool

    @cute.jit
    def __call__(self, x, args, m: Int32, o: Int32, stream):
        k, h = self.inputs.width, self.down.width
        # Count 128-column tiles first to avoid overflowing combined element counts.
        total = m * (k // 128) + o * (h // 128) + 2 * h * (k // 128)
        self.kernel(x, args, m, o).launch(
            grid=(total // (2 * self.warps), 1, 1),
            block=(32 * self.warps, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32, o: Int32):
        gu, down, eq, rg, rd, f, qx, sx, qg, sg, qd, sd = args
        k, h = self.inputs.width, self.down.width
        nx = m * k // 256
        ng = 2 * h * k // 256
        warp = cute.arch.block_idx()[0] * self.warps + cute.arch.warp_idx()
        if cutlass.const_expr(self.weights_first):
            nw = ng + o * h // 256
            if warp < nw:
                warp += nx
            else:
                warp -= nw
        if warp < nx:
            self.inputs.pack(x, qx, sx, warp, f[0], eq)
        elif warp < nx + ng:
            self.inputs.pack(gu, qg, sg, warp - nx, f[1], rg, h)
        else:
            self.down.pack(down, qd, sd, warp - nx - ng, f[3], rd)


@dataclass(frozen=True)
class HandoffPack(PairPack):
    """Two lanes per 16 BF16s. Trigger only the waiting projection GEMM."""

    pack_warps = 8
    trigger = True

    def __post_init__(self):
        if not self.fixed or self.width != 512:
            raise ValueError("Expected a fixed K512 projection")

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        # For BF16 peaks this rounds to the same E4M3 grid. Scale codes
        # are clamped to 8..126, so rebiasing the exponent is sufficient.
        s6 = self._e4m3_scale(peak * (Float32(1 / 6) / outer))
        s4 = self._e4m3_scale(peak * (Float32(1 / 4) / outer))
        c6 = s6.bitcast(Uint8)
        c4 = s4.bitcast(Uint8)
        off = outer.bitcast(Int32) - Int32(7 << 23)
        f6 = (off + (Int32(c6) << 20)).bitcast(Float32)
        f4 = (off + (Int32(c4) << 20)).bitcast(Float32)
        e6, word = self._candidate(values, f6, False)
        e4, alt = self._candidate(values, f4, False)
        scale = c6
        if e4 < e6:
            scale, word = c4, alt
        return word, scale

    @cute.jit
    def _local_candidate(self, values, factor):
        # Each factor is a positive normal E4M3 code times 2^-7 or 2^-10.
        inv = nvvm.inline_ptx_hl(
            "{.reg .f32 r, delta, nr; rcp.approx.f32 r, {$r0}; "
            "neg.f32 nr, r; fma.rn.f32 delta, nr, {$r0}, 0f3F800000; "
            "fma.rn.f32 {$w0}, delta, r, r;}",
            write_only_types=[Float32],
            read_only_args=[factor],
        )
        word = Int32(0)
        loss = Float32(0)
        for j in cutlass.range_constexpr(4):
            a, b = values[2 * j], values[2 * j + 1]
            pair = Int32(self._quantize_pair(a * inv, b * inv))
            word |= (pair & 255) << (8 * j)
            u, v = self._decode_native_pair(pair)
            da, db = a - u * factor, b - v * factor
            loss += da * da + db * db
        return loss, word
