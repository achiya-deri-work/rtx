"""SM120 study. Pack both native NVFP4 orientations from one BF16 read."""

from dataclasses import dataclass

import cutlass
from cutlass import Float8E4M3FN, Float32, Int16, Int32, Uint8, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from rtx.kernels.mxfp8_saved import launch, load_bf4


@cute.jit
def encode(v, outer, square: cutlass.Constexpr):
    peak = Int32(0)
    for i in cutlass.range_constexpr(8):
        peak = cutlass.max(peak, v[i].bitcast(Int32) & 0x7FFFFFFF)
    if cutlass.const_expr(square):
        peak = nvvm.redux_sync(peak, nvvm.ReductionKind.MAX, Int32(-1))
    else:
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 16))
    raw = peak.bitcast(Float32) / (Float32(6) * outer)
    raw = cute.arch.fmin(cute.arch.fmax(raw, 0.015625, nan=True), 448.0, nan=True)
    sc = nvvm.inline_ptx_hl(
        "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r0};",
        write_only_types=[Int16],
        read_only_args=[raw],
    )
    code = Uint8(sc & Int16(255))
    inv = (Float32(1) / outer) / Float32(code.bitcast(Float8E4M3FN))
    word = Uint32(0)
    for i in cutlass.range_constexpr(4):
        pair = nvvm.inline_ptx_hl(
            "{.reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, {$r1}, {$r0}; mov.b16 {$w0}, {b, 0};}",
            write_only_types=[Int16],
            read_only_args=[v[2 * i] * inv, v[2 * i + 1] * inv],
        )
        word |= Uint32(pair) << (8 * i)
    return word, code


@cute.jit
def transpose_codes(bits, lane):
    # Three butterfly steps exchange one bit of row and column each.
    # The high bit lives in the lane ID for both axes and is swapped at store.
    for i in cutlass.range_constexpr(3):
        dist = 1 << i
        mask = Uint32(0x0F0F0F0F)
        if cutlass.const_expr(i == 1):
            mask = Uint32(0x00FF00FF)
        if cutlass.const_expr(i == 2):
            mask = Uint32(0x0000FFFF)
        send = (bits >> (4 * dist)) & mask
        if lane & dist:
            send = bits & mask
        recv = cute.arch.shuffle_sync_bfly(send, dist)
        if lane & dist:
            bits = (bits & (~mask)) | recv
        else:
            bits = (bits & mask) | (recv << (4 * dist))
    return bits


@cute.jit
def store(q, s, word, scale, r, b, side, width):
    nvvm.inline_ptx_hl(
        "st.global.u32 [{$r0}], {$r1};",
        read_only_args=[q.iterator + (r * width) // 2 + b * 8 + side * 4, word],
    )
    if side == 0:
        pos = (
            (r // 128 * (width // 128) + b // 8) * 1024
            + (r % 32) * 16
            + (r // 32 % 4) * 4
            + b % 4
            + (b // 4 % 2) * 512
        )
        s[pos] = scale


@dataclass(frozen=True)
class Both:
    square: bool

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args, m, k).launch(
            grid=(k // 32, m // 32, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, m: Int32, k: Int32):
        outer, q, s, qt, st = args
        bx, by, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        br = by * 2 + warp // 2
        bc = bx * 2 + warp % 2
        r = lane % 16
        col = lane // 16 * 8
        vals = cute.make_rmem_tensor(8, Float32)
        for t in cutlass.range_constexpr(2):
            chunk = load_bf4(x, (br * 16 + r) * k + bc * 16 + col + 4 * t)
            for j in cutlass.range_constexpr(4):
                vals[t * 4 + j] = chunk[j]
        bits, code = encode(vals, outer[0], self.square)
        store(q, s, bits, code, br * 16 + r, bc, lane // 16, k)
        if cutlass.const_expr(self.square):
            trans = transpose_codes(bits, lane)
            store(qt, st, trans, code, bc * 16 + lane % 8 + col, br, r // 8, m)
        else:
            buf = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout((1024,))
            )
            for j in cutlass.range_constexpr(8):
                buf[warp * 256 + r * 16 + ((col + j) ^ r)] = vals[j]
            cute.arch.sync_threads()
            for j in cutlass.range_constexpr(8):
                vals[j] = buf[warp * 256 + (col + j) * 16 + (r ^ (col + j))]
            trans, other = encode(vals, outer[0], False)
            store(qt, st, trans, other, bc * 16 + r, br, lane // 16, m)


def pack(x, outer, outputs, square):
    launch(Both(square), *x.shape, x, outer, *outputs)
