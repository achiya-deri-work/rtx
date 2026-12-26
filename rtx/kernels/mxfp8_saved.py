"""CuTe primitives for row-scaled saved activations and token-axis dW operands."""

from dataclasses import dataclass
from functools import lru_cache

import cutlass
import torch
from cutlass import (
    BFloat16,
    Float8E4M3FN,
    Float16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    cute,
)
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

_TYPES = {
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.int32: Int32,
    torch.int64: Int64,
    torch.uint8: Uint8,
}


# These operators have value-based schedules and an identical dynamic ABI.
# Unrelated launchers (including external experiment classes) remain JIT-only.
_OBJECT_OPS = frozenset(
    f"rtx.kernels.{name}" for name in (
        "mxfp8_moe_saved.Derivative", "mxfp8_saved_dw.Reblock",
        "mxfp8_vector_quad.VectorQuad", "eden_direct.RoundAxes",
        "eden_dual_gradient.GuardedDualGradient", "eden_projection.DensePack",
        "projection_pipeline.Pack", "situ_eden_adjoint.CorrectedDerivative",
        "situ_eden_peaks.Peaks", "situ_eden_peaks.GradientPeaks",
        "situ_partner_tile.DenseJoint", "expert_muon.FullMomentum",
        "expert_muon.FullPublish",
    )
)


@lru_cache(maxsize=128)
def _compile(op, types, device):
    tensors = tuple(
        cute.runtime.make_fake_tensor(t, (cute.sym_int(),), stride=(1,), assumed_align=t.width // 8)
        for t in types
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    from ._expert_cache import compile_static

    # Rows and width are runtime Int32s. The ordered dtype list also fixes
    # tensor count, alignment and byte-view interpretation.
    return compile_static(
        ("saved_operands", op, tuple(t.__name__ for t in types)),
        op, tensors[0], tensors[1:], Int32(1), Int32(1), stream,
        options="--enable-tvm-ffi --opt-level 3",
        enabled=f"{type(op).__module__}.{type(op).__qualname__}" in _OBJECT_OPS,
    )


def launch(op, rows, width, *args):
    # Use byte views for both FP8 formats. The compiler sees the exact BF16
    # decode boundary, including the special exponent codes 0 and 255.
    args = tuple((x.view(torch.uint8) if x.element_size() == 1 else x).view(-1) for x in args)
    with torch.cuda.device(args[0].device):
        fn = _compile(op, tuple(_TYPES[x.dtype] for x in args), args[0].device.index)
        fn(args[0], args[1:], rows, width)


@cute.jit
def decode(data, codes, index, e8m0: cutlass.Constexpr):
    code = Int32(codes[index // 32])
    scale = (code << 23).bitcast(Float32)
    if code == 0:
        scale = Float32(5.877471754111438e-39)
    if cutlass.const_expr(e8m0):  # noqa: SIM102
        if code == 255:
            scale = Float32(float("nan"))
    return Float32(BFloat16(Float32(data[index].bitcast(Float8E4M3FN)) * scale))


@cute.jit
def scale_for(peak, minimum: cutlass.Constexpr):
    # The GLU projection uses minimum code 1.
    # Reblocked dW and expert inputs preserve code 0.
    code = cutlass.max((peak >> 23) - 8 + Int32((peak & 0x7FFFFF) > 0x600000), minimum)
    inv = ((Int32(254) - cutlass.max(1, code)) << 23).bitcast(Float32)
    if peak > 0x7F800000:
        code = Int32(255)
        inv = Float32(float("nan")) if cutlass.const_expr(minimum == 1) else Float32(0.0)
    return inv, Uint8(code)


@cute.jit
def quantize(value, minimum: cutlass.Constexpr):
    peak = nvvm.redux_sync(value.bitcast(Int32) & 0x7FFFFFFF, nvvm.ReductionKind.MAX, Int32(-1))
    inv, code = scale_for(peak, minimum)
    return Float8E4M3FN(value * inv).bitcast(Uint8), code


@cute.jit
def load_bf4(data, idx):
    a, b = nvvm.inline_ptx_hl(
        "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
        write_only_types=[Uint32, Uint32],
        read_only_args=[data.iterator + idx],
    )
    return (
        Float32(Uint16(a).bitcast(BFloat16)),
        Float32(Uint16(a >> 16).bitcast(BFloat16)),
        Float32(Uint16(b).bitcast(BFloat16)),
        Float32(Uint16(b >> 16).bitcast(BFloat16)),
    )


@cute.jit
def store_bf4(data, idx, values):
    words = cute.make_rmem_tensor((2,), Uint32)
    for j in cutlass.range_constexpr(2):
        words[j] = nvvm.inline_ptx_hl(
            "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[Uint32],
            read_only_args=[values[2 * j + 1], values[2 * j]],
        )
    nvvm.inline_ptx_hl(
        "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
        read_only_args=[data.iterator + idx, words[0], words[1]],
    )


@cute.jit
def load4(data, codes, idx, e8m0: cutlass.Constexpr, bf16_decode: cutlass.Constexpr = False):
    word = nvvm.inline_ptx_hl(
        "ld.global.u32 {$w0}, [{$r0}];", write_only_types=[Uint32], read_only_args=[data.iterator + idx]
    )
    code = Int32(codes[idx // 32])
    scale = (code << 23).bitcast(Float32)
    if code == 0:
        scale = Float32(5.877471754111438e-39)
    if cutlass.const_expr(e8m0):  # noqa: SIM102
        if code == 255:
            scale = Float32(float("nan"))
    values = cute.make_rmem_tensor((4,), Float32)
    for k in cutlass.range_constexpr(2):
        if cutlass.const_expr(bf16_decode):
            pair = nvvm.cvt_e4m3x2_word_to_bf16x2(word.bitcast(Int32), 16 * k).bitcast(Uint32)
        else:
            pair = nvvm.inline_ptx_hl(
                "cvt.rn.f16x2.e4m3x2 {$w0}, {$r0};",
                write_only_types=[Uint32],
                read_only_args=[Uint16(word >> (16 * k))],
            )
        for j in cutlass.range_constexpr(2):
            x = Float32(Uint16(pair >> (16 * j)).bitcast(BFloat16 if cutlass.const_expr(bf16_decode) else Float16))
            values[k * 2 + j] = Float32(BFloat16(x * scale))
    return values


@cute.jit
def quantize_store4(values, data, idx, minimum: cutlass.Constexpr = 0):
    peak = Int32(0)
    for j in cutlass.range_constexpr(4):
        peak = cutlass.max(peak, values[j].bitcast(Int32) & 0x7FFFFFFF)
    for delta in cutlass.range_constexpr(3):
        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1 << delta))
    inv, code = scale_for(peak, minimum)
    bits = Uint32(0)
    for j in cutlass.range_constexpr(2):
        pair = nvvm.inline_ptx_hl(
            "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[Uint16],
            read_only_args=[values[2 * j + 1] * inv, values[2 * j] * inv],
        )
        bits |= Uint32(pair) << (16 * j)
    nvvm.inline_ptx_hl("st.global.u32 [{$r0}], {$r1};", read_only_args=[data.iterator + idx, bits])
    return code, bits


@cute.jit
def store4(values, data, codes, idx, scale_idx, lane):
    code, _ = quantize_store4(values, data, idx)
    if lane % 8 == 0:
        codes[scale_idx] = code


@dataclass(frozen=True)
class Unpack:
    bf16_decode: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, h: Int32, stream):
        self.kernel(x, *args, Int64(m) * h).launch(
            grid=(cute.ceil_div(Int64(m) * h, 1024), 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, codes, y, size: Int64):
        i = Int64(cute.arch.block_idx()[0]) * 1024 + cute.arch.thread_idx()[0] * 4
        if i < size:
            values = load4(x, codes, i, False, self.bf16_decode)
            store_bf4(y, i, values)


@cute.jit
def sigmoid(x):
    return Float32(1.0) / (Float32(1.0) + cute.math.exp2(-x * 1.4426950408889634, fastmath=True))


@cute.jit
def _tanh(x):
    return nvvm.inline_ptx_hl("tanh.approx.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x])


@dataclass(frozen=True)
class Product:
    activation: str
    backward: bool = False
    packed: bool = False
    mx_forward: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, h: Int32, stream):
        groups = cute.ceil_div(h, 32)
        self.kernel((x, *args), m, h, groups).launch(
            grid=(cute.ceil_div(m * groups, 16), 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, args, m: Int32, h: Int32, groups: Int32):
        lane = cute.arch.lane_idx()
        start = cute.arch.block_idx()[0] * 16 + cute.arch.warp_idx()
        for j in cutlass.range_constexpr(4):
            block = start + j * 4
            if block < m * groups:
                row = Int64(block // groups)
                col = block % groups * 32 + lane
                off = row * h + col
                idx = row * 2 * h + col
                if cutlass.const_expr(self.activation == "decode"):
                    if col < h:
                        args[2][off] = BFloat16(decode(args[0], args[1], Int64(block) * 32 + lane, False))
                else:
                    gate, up = Float32(0.0), Float32(0.0)
                    if col < h:
                        if cutlass.const_expr(self.backward and self.packed):
                            pos = row * 2 * groups * 32 + col
                            gate = decode(args[0], args[3], pos, False)
                            up = decode(args[0], args[3], pos + groups * 32, False)
                        else:
                            gate, up = Float32(args[0][idx]), Float32(args[0][idx + h])
                    if cutlass.const_expr(self.activation == "silu"):
                        s = sigmoid(gate)
                        a = gate * s
                        da = s * (1.0 + gate * (1.0 - s))
                    elif cutlass.const_expr(self.activation == "gelu"):
                        cdf = 0.5 * (1.0 + cute.erf(gate * 0.7071067811865476))
                        a = gate * cdf
                        da = cdf + gate * 0.3989422804014327 * cute.exp(-0.5 * gate * gate)
                    elif cutlass.const_expr(self.activation == "relu"):
                        a = cute.arch.fmax(gate, Float32(0.0), nan=True)
                        da = Float32(gate > 0.0)
                    else:
                        s = sigmoid(gate)
                        g, u = _tanh(gate * 0.25), _tanh(up * 0.04)
                        a = 4.0 * g * s
                        da = (1.0 - g * g) * s + a * (1.0 - s)
                        up = 25.0 * u
                    if cutlass.const_expr(self.backward):
                        if col < h:
                            dy = Float32(args[1][off])
                            du = dy * a
                            if cutlass.const_expr(self.activation == "situ"):
                                du *= 1.0 - u * u
                            args[2][idx] = BFloat16(dy * up * da)
                            args[2][idx + h] = BFloat16(du)
                    else:
                        value = a * up
                        if cutlass.const_expr(self.packed):
                            p, code = quantize(value, 1)
                            args[2][Int64(block) * 32 + lane] = p
                            if lane == 0:
                                args[3][block] = code
                            if cutlass.const_expr(self.mx_forward):
                                value = Float32(p.bitcast(Float8E4M3FN)) * (Int32(code) << 23).bitcast(
                                    Float32
                                )
                        if col < h:
                            args[1][off] = BFloat16(value)


@dataclass(frozen=True)
class VectorSiLU:
    backward: bool
    packed: bool
    mx_forward: bool
    threads: int
    rows_first: bool
    bf16_decode: bool = False

    @cute.jit
    def __call__(self, x, args, m: Int32, h: Int32, stream):
        grid = (cute.ceil_div(h, self.threads * 4), m, 1)
        if cutlass.const_expr(self.rows_first):
            grid = (m, cute.ceil_div(h, self.threads * 4), 1)
        self.kernel(x, args, m, h).launch(grid=grid, block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x, args, m: Int32, h: Int32):
        tile, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.rows_first):
            row, tile, _ = cute.arch.block_idx()
        col = tile * self.threads * 4 + cute.arch.thread_idx()[0] * 4
        if col < h:
            index = Int64(row) * h + col
            offset = Int64(row) * 2 * h + col
            if cutlass.const_expr(self.backward and self.packed):
                g = load4(x, args[2], offset, False, self.bf16_decode)
                u = load4(x, args[2], offset + h, False, self.bf16_decode)
            else:
                g = load_bf4(x, offset)
                u = load_bf4(x, offset + h)
            if cutlass.const_expr(self.backward):
                grad = load_bf4(args[0], index)
            dg = cute.make_rmem_tensor((4,), Float32)
            du = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                sig = sigmoid(g[j])
                if cutlass.const_expr(self.backward):
                    dg[j] = grad[j] * u[j] * (sig * (1.0 + g[j] * (1.0 - sig)))
                    du[j] = grad[j] * (g[j] * sig)
                else:
                    dg[j] = g[j] * sig * u[j]
            if cutlass.const_expr(self.backward):
                store_bf4(args[1], offset, dg)
                store_bf4(args[1], offset + h, du)
            else:
                if cutlass.const_expr(self.packed):
                    code, word = quantize_store4(dg, args[1], index, 1)
                    if col % 32 == 0:
                        args[2][index // 32] = code
                    if cutlass.const_expr(self.mx_forward):
                        scale = (Int32(code) << 23).bitcast(Float32)
                        for j in cutlass.range_constexpr(4):
                            dg[j] = Float32(Uint8(word >> (8 * j)).bitcast(Float8E4M3FN)) * scale
                store_bf4(args[0], index, dg)
