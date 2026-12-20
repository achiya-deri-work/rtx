"""Experimental SM120 grouped NVFP4 gate/up with BF16 training state."""

import cutlass
from cutlass import Float32, Int32, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .nvfp4_quant import NVFP4QuantKernel
from .pingpong import PingPongGemm


@cute.jit
def _pair(a, b):
    return nvvm.inline_ptx_hl(
        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Uint32],
        read_only_args=[b, a],
    )


@cute.jit
def _store8(ptr, words):
    nvvm.inline_ptx_hl(
        "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[ptr, words[0], words[1], words[2], words[3]],
    )


@cute.jit
def _tanh(x):
    # FP32 small-argument polynomial and exponential branches used by
    # the compiled reference. tanh.approx alone changes BF16 rounding.
    return nvvm.inline_ptx_hl(
        "{ .reg .f32 a,b,p,t; .reg .pred larger; "
        "abs.ftz.f32 a, {$r0}; setp.ge.f32 larger, a, 0f3F19999A; "
        "mul.f32 b, a, 0f4038AA3B; ex2.approx.ftz.f32 b, b; "
        "add.f32 b, b, 0f3F800000; rcp.approx.ftz.f32 b, b; "
        "fma.rn.ftz.f32 b, b, 0fC0000000, 0f3F800000; "
        "copysign.f32 b, {$r0}, b; mul.f32 t, a, a; "
        "fma.rn.ftz.f32 p, 0f3C80F082, t, 0fBD563CAE; "
        "fma.rn.ftz.f32 p, p, t, 0f3E085941; "
        "fma.rn.ftz.f32 p, p, t, 0fBEAAA9ED; "
        "mul.f32 p, p, t; fma.rn.ftz.f32 p, p, {$r0}, {$r0}; "
        "selp.f32 {$w0}, b, p, larger; }",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def _divide(x, denom):
    return nvvm.inline_ptx_hl(
        "div.full.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32],
        read_only_args=[x, denom],
    )


class GateEpilogue(PingPongGemm):
    glu = True
    # Only the MMA mainloop needs ordered turns. Direct stores share no scratch.
    order_depth = 1
    _e4m3_scale = NVFP4QuantKernel._e4m3_scale
    _quantize_pair = NVFP4QuantKernel._quantize_pair

    @cute.jit
    def _pack(self, words, row, col, outer, packed, scales):
        values = cute.make_rmem_tensor((8,), Float32)
        peak = Int32(0)
        for j in cutlass.range_constexpr(8):
            bits = (words[j // 2] << (16 - 16 * (j % 2))) & Uint32(0xFFFF0000)
            values[j] = bits.bitcast(Float32)
            peak = cutlass.max(peak, values[j].bitcast(Int32) & 0x7FFFFFFF)
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
        scale = self._e4m3_scale(peak.bitcast(Float32) / (Float32(6.0) * outer))
        if cute.arch.lane_idx() % 2 == 0:
            block = col // 16
            offset = (row // 128 * (self.n // 256) + block // 8) * 1024
            offset += (
                row % 32 * 16 + (row // 32) % 4 * 4 + block % 4 + (block // 4) % 2 * 512
            )
            flat = cute.make_tensor(
                scales.iterator, cute.make_layout(cute.size(scales))
            )
            flat[offset] = scale
        inv = (Float32(1.0) / outer) / Float32(scale)
        word = Uint32(0)
        for j in cutlass.range_constexpr(4):
            code = self._quantize_pair(values[2 * j] * inv, values[2 * j + 1] * inv)
            word = word | (Uint32(code) << (8 * j))
        nvvm.inline_ptx_hl(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[packed.iterator + row * (self.n // 4) + col // 2, word],
        )

    def _setup_groups(self):
        # This register mapping is specific to the 2x2 SM120 warp tiling.
        identity = cute.make_identity_tensor((128, 128))
        for thread in range(128):
            frag = self.tiled_mma.get_slice(thread).partition_C(identity)
            for i in range(0, 16, 2):
                r, c = map(int, frag[i])
                if c not in (0, 2, 4, 6, 16, 18, 20, 22) or any(
                    tuple(map(int, frag[i + 16 * j + k])) != (r, c + delta + k)
                    for j, delta in enumerate((0, 8, 32, 40, 64, 72, 96, 104))
                    for k in (0, 1)
                ):
                    raise ValueError("Incompatible gate/up fragment ownership")

    @cute.jit
    def store_glu(self, acc, coords, out, args, tile, wg, partials):
        factors, pre = args[0], args[1]
        peak = Int32(0)
        scale = factors[0] * factors[1]
        h = self.n // 2
        for i in cutlass.range_constexpr(0, 16, 2):
            r, c = coords[i]
            row = tile[2] * self.m + tile[0] * 128 + r
            col = tile[1] * 64 + c // 16 * 32 + c % 8 * 4
            gate = cute.make_rmem_tensor((4,), Uint32)
            up = cute.make_rmem_tensor((4,), Uint32)
            product = cute.make_rmem_tensor((4,), Uint32)
            for j in cutlass.range_constexpr(4):
                k = i + j * 16
                gate[j] = _pair(acc[k] * scale, acc[k + 1] * scale)
                up[j] = _pair(acc[k + 64] * scale, acc[k + 65] * scale)
            start = row * self.n + col
            _store8(pre.iterator + start, gate)
            _store8(pre.iterator + start + h, up)
            for j in cutlass.range_constexpr(4):
                pair = cute.make_rmem_tensor((2,), Float32)
                for t in cutlass.range_constexpr(2):
                    g = ((gate[j] << (16 - 16 * t)) & Uint32(0xFFFF0000)).bitcast(
                        Float32
                    )
                    u = ((up[j] << (16 - 16 * t)) & Uint32(0xFFFF0000)).bitcast(Float32)
                    denom = Float32(1.0) + cute.math.exp2(
                        -g * 1.4426950408889634, fastmath=True
                    )
                    if cutlass.const_expr(self.activation == "situ"):
                        sig = _divide(Float32(1.0), denom)
                        pair[t] = (4 * _tanh(g * 0.25) * sig) * (25 * _tanh(u * 0.04))
                    else:
                        pair[t] = _divide(g, denom) * u
                    # Inductor fuses the baseline product with AMAX and
                    # reduces the full FP32 value before its BF16 store.
                    if cutlass.const_expr(not self.pack_product):
                        peak = cutlass.max(peak, pair[t].bitcast(Int32) & 0x7FFFFFFF)
                product[j] = _pair(pair[0], pair[1])
            _store8(out.iterator + row * h + col, product)
            if cutlass.const_expr(self.pack_product):
                self._pack(product, row, col, args[2][0], args[3], args[4])
        if cutlass.const_expr(not self.pack_product):
            maxima = args[2]
            maximum = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
            if cute.arch.lane_idx() == 0:
                idx = ((tile[2] * self.tiles_m + tile[0]) * self.tiles_n + tile[1]) * 4
                maxima[idx + cute.arch.warp_idx() % 4] = maximum.bitcast(Float32)
