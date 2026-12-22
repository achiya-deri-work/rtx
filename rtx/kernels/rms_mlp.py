"""SM120 RMSNorm producer for feature-axis MXFP8 gate operands."""

from dataclasses import dataclass
from functools import lru_cache

from .mx_attention_cute import (
    BFloat16,
    Float32,
    Int32,
    Uint8,
    Uint32,
    _bf4,
    _encode,
    _fp4,
    _store_pair,
    _sum,
    cute,
    cutlass,
    nvvm,
)


@dataclass(frozen=True)
class _Normalize:
    width: int
    dense: bool
    packed: bool
    warps: int
    residual: bool

    @cute.jit
    def __call__(self, x, w, inv, z, q, s, skip, summed, rows: Int32, eps: Float32, stream):
        self.kernel(x, w, inv, z, q, s, skip, summed, rows, eps).launch(
            grid=(cute.ceil_div(rows, self.warps), 1, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, w, inv, z, q, s, skip, summed, rows: Int32, eps: Float32):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0] * self.warps + tid // 32
        lane = tid % 32
        if row < rows:
            chunks = cutlass.const_expr((self.width + 127) // 128)
            values = cute.make_rmem_tensor((chunks, 4), Float32)
            values.fill(0.0)
            ss = Float32(0.0)
            for i in cutlass.range_constexpr(chunks):
                col = i * 128 + lane * 4
                if col < self.width:
                    part = _bf4(x, row * self.width + col)
                    if cutlass.const_expr(self.residual):
                        other = _bf4(skip, row * self.width + col)
                    for j in cutlass.range_constexpr(4):
                        values[i, j] = part[j]
                        if cutlass.const_expr(self.residual):
                            values[i, j] = Float32(BFloat16(part[j] + other[j]))
                        ss += values[i, j] * values[i, j]
                    if cutlass.const_expr(self.residual):
                        for j in cutlass.range_constexpr(0, 4, 2):
                            _store_pair(summed, row * self.width + col + j, values[i, j], values[i, j + 1])
            r = cute.math.rsqrt(_sum(ss, 32) * (1.0 / self.width) + eps, fastmath=True)
            if lane == 0:
                inv[row] = r
            for i in cutlass.range_constexpr(chunks):
                col = i * 128 + lane * 4
                base = row * self.width + col
                peak = Int32(0)
                if col < self.width:
                    weight = _fp4(w, col)
                    for j in cutlass.range_constexpr(4):
                        # Preserve the BF16 boundary before the E4M3 conversion.
                        v = Float32(BFloat16((values[i, j] * r) * weight[j]))
                        values[i, j] = v
                        peak = cutlass.max(peak, v.bitcast(Int32) & 0x7FFFFFFF)
                    if cutlass.const_expr(self.dense):
                        for j in cutlass.range_constexpr(0, 4, 2):
                            _store_pair(z, base + j, values[i, j], values[i, j + 1])
                if cutlass.const_expr(self.packed):
                    # A full warp participates even on a partial 128-column tail.
                    for bit in cutlass.range_constexpr(3):
                        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1 << bit))
                    if col < self.width:
                        # Match the ordinary MLP infinity rounding, including
                        # scale code zero for blocks of zeros.
                        code = cutlass.max((peak >> 23) - 8 + Int32((peak & 0x7FFFFF) > 0x600000), 0)
                        factor = ((Int32(254) - cutlass.max(code, 1)) << 23).bitcast(Float32)
                        if peak > 0x7F800000:
                            code = Int32(255)
                            factor = Float32(0.0)
                        if lane % 8 == 0:
                            s[base // 32] = Uint8(code)
                        a = _encode(values[i, 0] * factor, values[i, 1] * factor)
                        b = _encode(values[i, 2] * factor, values[i, 3] * factor)
                        word = Uint32(a) | (Uint32(b) << 16)
                        nvvm.inline_ptx_hl(
                            "st.global.b32 [{$r0}], {$r1};", read_only_args=[q.iterator + base, word]
                        )


@lru_cache(maxsize=64)
def compile_normalize(op, device_index):
    def tensor(dtype):
        return cute.runtime.make_fake_tensor(
            dtype, (cute.sym_int(),), stride=(1,), assumed_align=dtype.width // 8
        )

    return cute.compile(
        op,
        tensor(BFloat16),
        tensor(Float32),
        tensor(Float32),
        tensor(BFloat16),
        tensor(Uint8),
        tensor(Uint8),
        tensor(BFloat16),
        tensor(BFloat16),
        Int32(1),
        Float32(1.0e-5),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def normalize(x, w, eps, policy, warps, outputs, skip=None, summed=None):
    inv, z, q, s = outputs
    # The constexpr branches remove all accesses to empty output slots.
    op = _Normalize(x.size(1), policy != "checkpointed", policy != "standard", warps, skip is not None)
    compile_normalize(op, x.device.index)(
        x.view(-1), w, inv, z.view(-1), q.view(-1), s.view(-1),
        (x if skip is None else skip).view(-1), (x if summed is None else summed).view(-1),
        x.size(0), eps
    )
