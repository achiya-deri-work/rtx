"""FP32 momentum, selected row preparation and weight publication for the Arm D study."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .expert_adamw import div, fma, read_f4, record_peak, write_f4
from .expert_gram import _pack
from .mxfp8_saved import load_bf4, store_bf4


# Momentum and master weights are consumed once per step. Prefer evicting
# them over the smaller Gram and direction tiles shared by the two streams.
@cute.jit
def stream_read_f4(x, i):
    return nvvm.inline_ptx_hl(
        "ld.global.cs.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[x.iterator + i],
    )


@cute.jit
def stream_write_f4(x, i, v):
    nvvm.inline_ptx_hl(
        "st.global.cs.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[x.iterator + i, v[0], v[1], v[2], v[3]],
    )


@cute.jit
def _half4(x, i):
    lo, hi = nvvm.inline_ptx_hl(
        "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
        write_only_types=[Uint32, Uint32],
        read_only_args=[x.iterator + i // 2],
    )
    return (
        Float32(Uint16(lo).bitcast(Float16)),
        Float32(Uint16(lo >> 16).bitcast(Float16)),
        Float32(Uint16(hi).bitcast(Float16)),
        Float32(Uint16(hi >> 16).bitcast(Float16)),
    )


@cute.jit
def _store_half4(x, i, vals, scale):
    lo = _pack(vals[0] * scale, vals[1] * scale)
    hi = _pack(vals[2] * scale, vals[3] * scale)
    nvvm.inline_ptx_hl(
        "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
        read_only_args=[x.iterator + i // 2, lo, hi],
    )


@cute.jit
def _shift(energy):
    # floor(log2(sqrt(energy))) from the biased FP32 exponent. A zero
    # group uses a finite shift too. Scaled magnitudes stay below 2**13.
    return Int32(12) - (((energy.bitcast(Int32) >> 23) - 127) >> 1)


@cute.jit
def _lookahead4(m, grad, clip, i, stream_grad: cutlass.Constexpr = False):
    old = stream_read_f4(m, i)
    if cutlass.const_expr(stream_grad):
        # Leave cache space for the other stream's repeatedly read Gram inputs.
        a, b = nvvm.inline_ptx_hl(
            "{.reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0; "
            "ld.global.L2::cache_hint.v2.b32 { {$w0}, {$w1} }, [{$r0}], policy;}",
            write_only_types=[Uint32, Uint32],
            read_only_args=[grad.iterator + i],
        )
        g = (
            Float32(Uint16(a).bitcast(BFloat16)),
            Float32(Uint16(a >> 16).bitcast(BFloat16)),
            Float32(Uint16(b).bitcast(BFloat16)),
            Float32(Uint16(b >> 16).bitcast(BFloat16)),
        )
    else:
        g = load_bf4(grad, i)
    mean = cute.make_rmem_tensor(4, Float32)
    out = cute.make_rmem_tensor(4, Float32)
    for j in cutlass.range_constexpr(4):
        # Clip is a separate FP32 operation in the Torch trainer. Keep
        # the compiler from contracting it into the lerp difference.
        v = nvvm.inline_ptx_hl(
            "mul.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[Float32],
            read_only_args=[g[j], clip[0]],
        )
        # Match both branches of ATen lerp, including rounding 0.95 to
        # FP32 before subtracting one for the large-weight branch.
        mean[j] = fma(Float32(0.05), v - old[j], old[j])
        out[j] = fma(Float32(-0.050000011920928955), mean[j] - v, mean[j])
    stream_write_f4(m, i, mean)
    return out


@dataclass(frozen=True)
class StreamMomentum:
    """Read two gradient vectors per lane and retain the BF16 lookahead in L2."""

    @cute.jit
    def __call__(self, m, args, n: Int32, d: Int32, stream):
        self.kernel(m, *args).launch(
            grid=(n // 2048, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, m, grad, clip, direction):
        for part in cutlass.range_constexpr(2):
            i = (cute.arch.block_idx()[0] * 2 + part) * 1024 + cute.arch.thread_idx()[0] * 4
            store_bf4(direction, i, _lookahead4(m, grad, clip, i, True))


@dataclass(frozen=True)
class FullMomentum:
    """Store the Torch EMA and emit BF16 or scaled FP16 lookahead."""

    collect_norm: bool = False
    # Optional [E,D,256] -> [E,2,D,128] lookahead. Master and EMA stay physical.
    split_width: int = 0

    def __post_init__(self):
        if self.split_width and (self.collect_norm or self.split_width != 1024):
            raise ValueError("Split lookahead requires D1024 and separate block norms")

    @cute.jit
    def __call__(self, m, args, n: Int32, d: Int32, stream):
        self.kernel(m, args).launch(
            grid=(n // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, m, args):
        grad, clip, direction = args[:3]
        i = (cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]) * 4
        out = _lookahead4(m, grad, clip, i)
        if cutlass.const_expr(self.split_width > 0):
            row = i // 256
            i = ((row // self.split_width * 2 + i // 128 % 2) * self.split_width
                 + row % self.split_width) * 128 + i % 128
        if cutlass.const_expr(self.collect_norm):
            energy = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                energy += out[j] * out[j]
            for j in cutlass.range_constexpr(5):
                energy += cute.arch.shuffle_sync_bfly(energy, 1 << j)
            if cute.arch.lane_idx() == 0:
                args[3][i // 128] = energy
            scale = ((Int32(127) + _shift(energy)) << 23).bitcast(Float32)
            _store_half4(direction, i, out, scale)
        else:
            store_bf4(direction, i, out)


@dataclass(frozen=True)
class NormalizeGram:
    """Undo the warp scale and normalize the full independent matrix."""

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, *args).launch(
            grid=(n // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, partial, inv):
        i = (cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]) * 4
        unscale = ((Int32(127) - _shift(partial[i // 128])) << 23).bitcast(Float32)
        _store_half4(x, i, _half4(x, i), unscale * inv[i // (256 * 768)])


@dataclass(frozen=True)
class FullPublish:
    """Apply decoupled decay and Muon, optionally recording BF16 peaks."""

    collect_peaks: bool = True
    compact_peaks: bool = False

    @cute.jit
    def __call__(self, w, args, n: Int32, d: Int32, stream):
        self.kernel(w, *args).launch(
            grid=(n // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, w, delta, model, peaks, rates):
        i = (cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]) * 4
        old = read_f4(w, i)
        if cutlass.const_expr(delta.element_type == Int32):
            step = _half4(delta, i)
        else:
            step = load_bf4(delta, i)
        values = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            values[j] = fma(rates[1], step[j], old[j] * rates[0])
        write_f4(w, i, values)
        store_bf4(model, i, values)
        if cutlass.const_expr(self.collect_peaks):
            record_peak(values, peaks, i, self.compact_peaks)


@cute.jit
def _lookahead(accumulated, gradient):
    # The existing state stores damped sums. 0.05 * accumulated is
    # PyTorch's EMA at full width. Only selected rows get damped in Dion3.
    return Float32(0.05) * (gradient + Float32(0.95) * accumulated)


@dataclass(frozen=True)
class Accumulate:
    down: bool
    nesterov: bool
    score_direction: bool

    @cute.jit
    def __call__(self, m, args, n: Int32, d: Int32, stream):
        self.kernel(m, *args).launch(
            grid=(n // 16, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, m, g, clip, l1, sq):
        b = cute.arch.block_idx()[0]
        t = cute.arch.thread_idx()[0]
        warp, lane = t // 32, t % 32
        row = b * 16 + warp
        # Keep the persistent momentum short-axis first for both layouts.
        # Transpose only the incoming down-gradient tile in shared memory.
        if cutlass.const_expr(self.down):
            tile = cutlass.memory.SmemAllocator().allocate_tensor(
                Uint32, cute.make_layout(768 * 9), byte_alignment=16
            )
            for i in cutlass.range_constexpr(6):
                r = i * 128 + t // 4
                k = t % 4
                addr = b // 16 * 768 * 256 + r * 256 + (b % 16) * 16 + k * 4
                x, y = nvvm.inline_ptx_hl(
                    "ld.global.v2.u32 { {$w0}, {$w1} }, [{$r0}];",
                    write_only_types=[Uint32] * 2,
                    read_only_args=[g.iterator + addr],
                )
                tile[r * 9 + 2 * k] = x
                tile[r * 9 + 2 * k + 1] = y
            cute.arch.sync_threads()
        total = Float32(0.0)
        energy = Float32(0.0)
        vals = cute.make_rmem_tensor(4, Float32)
        for i in cutlass.range_constexpr(6):
            col = (32 * i + lane) * 4
            addr = row * 768 + col
            old = read_f4(m, addr)
            if cutlass.const_expr(not self.down):
                gr = load_bf4(g, addr)
            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.down):
                    word = tile[(col + j) * 9 + warp // 2]
                    grad = Float32(Uint16(word >> (16 * (warp % 2))).bitcast(BFloat16))
                else:
                    grad = gr[j]
                clipped = grad * clip[0]
                v = old[j] + clipped
                vals[j] = v
                direction = v
                if cutlass.const_expr(self.nesterov):
                    direction = _lookahead(v, clipped)
                if cutlass.const_expr(self.score_direction):
                    total += cute.abs(direction)
                else:
                    total += cute.abs(v)
                energy += direction * direction
            write_f4(m, addr, vals)
        for i in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, 1 << i)
            energy += cute.arch.shuffle_sync_bfly(energy, 1 << i)
        if lane == 0:
            l1[row] = total
            sq[row] = energy


@dataclass(frozen=True)
class Gather:
    down: bool
    rows: int
    nesterov: bool

    @cute.jit
    def __call__(self, m, args, n: Int32, d: Int32, stream):
        self.kernel(m, *args).launch(
            grid=(n * self.rows, 1, 1), block=(192, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, m, ids, scale, x, g, clip):
        b = cute.arch.block_idx()[0]
        t = cute.arch.thread_idx()[0]
        mat = b // self.rows
        if cutlass.const_expr(self.rows == 64):
            row = mat * 256 + ids[b]
        else:
            row = b
        off = row * 768 + t * 4
        v = read_f4(m, off)
        factor = scale[mat]
        # Re-read the selected BF16 gradients only. Never persist the
        # lookahead as momentum or allocate a full FP32 direction buffer.
        if cutlass.const_expr(self.nesterov and not self.down):
            grad4 = load_bf4(g, off)
        out = cute.make_rmem_tensor(4, Float32)
        for i in cutlass.range_constexpr(4):
            value = v[i]
            if cutlass.const_expr(self.nesterov):
                if cutlass.const_expr(self.down):
                    idx = (mat * 768 + t * 4 + i) * 256 + row % 256
                    grad = Float32(g[idx])
                else:
                    grad = grad4[i]
                value = _lookahead(value, grad * clip[0])
            out[i] = value * factor
        lo = _pack(out[0], out[1])
        hi = _pack(out[2], out[3])
        nvvm.inline_ptx_hl(
            "st.global.v2.u32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[x.iterator + (b * 192 + t) * 2, lo, hi],
        )
        write_f4(m, off, (v[0] * 0.95, v[1] * 0.95, v[2] * 0.95, v[3] * 0.95))


@dataclass(frozen=True)
class Publish:
    down: bool
    rows: int
    lr_scale: float

    @cute.jit
    def __call__(self, w, args, n: Int32, d: Int32, stream):
        self.kernel(w, *args).launch(
            grid=(n // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, w, direction, index, model, peaks, lr):
        t = cute.arch.thread_idx()[0]
        pos = (cute.arch.block_idx()[0] * 256 + t) * 4
        old = read_f4(w, pos)
        mat = pos // (256 * 768)
        rate = lr[0] * Float32(self.lr_scale)
        decay = 1.0 - 0.1 * lr[0]
        values = cute.make_rmem_tensor(4, Float32)
        for i in cutlass.range_constexpr(4):
            if cutlass.const_expr(self.down):
                row, col = (pos + i) % 256, pos // 256 % 768
            else:
                row, col = pos // 768 % 256, (pos + i) % 768
            if cutlass.const_expr(self.rows == 64):
                src = index[mat * 256 + row]
            else:
                src = row
            value = old[i] * decay
            if src >= 0:
                j = (mat * self.rows + src) * 768 + col
                word = direction[j // 2]
                delta = Float32(Uint16(word >> (16 * (j % 2))).bitcast(Float16))
                value -= rate * delta
            values[i] = value
        write_f4(w, pos, values)
        store_bf4(model, pos, values)
        record_peak(values, peaks, pos)


@dataclass(frozen=True)
class NormMomentum:
    """Accumulate the squared norm of the BF16 lookahead with the FP32 EMA.

    Keep the reference's four vector accumulators, stride and descending
    reduction tree. Each output is one of 16 warp sums per partition.
    """

    parts: int
    unroll: int = 2
    threads: int = 256
    elements: int = 196608

    def __post_init__(self):
        if (
            (self.elements, self.parts) not in ((196608, 5), (196608, 9), (262144, 3), (262144, 6))
            or self.unroll not in (2, 4, 8)
            or self.threads not in (128, 256)
        ):
            raise ValueError("Unsupported BF16 norm reduction")

    @cute.jit
    def __call__(self, m, args, n: Int32, d: Int32, stream):
        self.kernel(m, *args).launch(
            grid=(n // self.elements * self.parts * (512 // self.threads), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, m, grad, clip, direction, partial):
        t = cute.arch.thread_idx()[0]
        idx = cute.arch.block_idx()[0] * self.threads + t
        mat = idx // (self.parts * 512)
        base = idx % (self.parts * 512)
        sums = cute.make_rmem_tensor(4, Float32)
        sums.fill(0.0)
        for k in cutlass.range((self.elements // 2048 + self.parts - 1) // self.parts, unroll=self.unroll):
            j4 = base + k * self.parts * 512
            if j4 < self.elements // 4:
                i = mat * self.elements + j4 * 4
                out = _lookahead4(m, grad, clip, i)
                for j in cutlass.range_constexpr(4):
                    v = Float32(BFloat16(out[j]))
                    sums[j] = fma(v, v, sums[j])
                store_bf4(direction, i, out)
        a = sums[0] + sums[1] + sums[2] + sums[3]
        for j in cutlass.range_constexpr(5):
            a += cute.arch.shuffle_sync_bfly(a, 16 >> j)
        if cute.arch.lane_idx() == 0:
            partial[idx // 32] = a


@dataclass(frozen=True)
class FinishNorm:
    """Reduce the warp sums and partitions, then round and clamp like Torch."""

    parts: int

    def __post_init__(self):
        if self.parts not in (3, 5, 6, 9):
            raise ValueError("Unsupported norm partition count")

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args[0]).launch(
            grid=(n, 1, 1), block=(32 * ((self.parts + 1) // 2), 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, out):
        t = cute.arch.thread_idx()[0]
        b = cute.arch.block_idx()[0]
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(32), byte_alignment=16
        )
        a = Float32(0.0)
        if t < 16 * self.parts:
            a = x[b * 16 * self.parts + t]
        for j in cutlass.range_constexpr(4):
            a += cute.arch.shuffle_sync_bfly(a, 8 >> j)
        if (t % 16 == 0) & (t < 16 * self.parts):
            sm[t // 16] = a
        cute.arch.sync_threads()
        if t < 32:
            z = Float32(0.0)
            if t < self.parts:
                z = sm[t]
            for j in cutlass.range_constexpr(5):
                z += cute.arch.shuffle_sync_bfly(z, 16 >> j)
            if t == 0:
                v = nvvm.inline_ptx_hl(
                    "sqrt.rn.f32 {$w0}, {$r0};",
                    write_only_types=[Float32],
                    read_only_args=[z],
                )
                out[b] = BFloat16(
                    cutlass.max(Float32(BFloat16(v)), Float32(BFloat16(1e-7)))
                )


@dataclass(frozen=True)
class NormalizeBF16:
    """Divide a contiguous physical direction in place, eight BF16s per lane."""

    elements: int = 256 * 768

    def __post_init__(self):
        if self.elements <= 0 or self.elements % 1024:
            raise ValueError("Expected complete 1024-element normalization tiles")

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args[0]).launch(
            grid=(self.elements // 1024, n, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, denom):
        tile, b, _ = cute.arch.block_idx()
        offset = b * (self.elements // 2) + (tile * 128 + cute.arch.thread_idx()[0]) * 4
        v = Float32(denom[b])
        words = nvvm.inline_ptx_hl(
            "ld.global.v4.u32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[x.iterator + offset],
        )
        y = cute.make_rmem_tensor(4, Uint32)
        for i in cutlass.range_constexpr(4):
            lo = Float32(Uint16(words[i]).bitcast(BFloat16))
            hi = Float32(Uint16(words[i] >> 16).bitcast(BFloat16))
            y[i] = nvvm.inline_ptx_hl(
                "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                write_only_types=[Uint32],
                read_only_args=[div(hi, v), div(lo, v)],
            )
        nvvm.inline_ptx_hl(
            "st.global.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[x.iterator + offset, y[0], y[1], y[2], y[3]],
        )


@dataclass(frozen=True)
class DelayedPublish:
    """Apply a dense prefix and hold the sampled full-minus-prefix correction."""

    group: int
    sample: bool
    settle: bool

    @cute.jit
    def __call__(self, w, args, n: Int32, d: Int32, stream):
        self.kernel(w, *args).launch(
            grid=(n // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, w, cheap, full, model, peaks, rates, pending):
        i = (cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]) * 4
        old, step = read_f4(w, i), load_bf4(cheap, i)
        if cutlass.const_expr(self.sample):
            direct = load_bf4(full, i)
            correction = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(4):
                correction[j] = direct[j] - step[j]
            if cutlass.const_expr(not self.settle):
                write_f4(pending, i, correction)
        else:
            correction = read_f4(pending, i)
        values = cute.make_rmem_tensor(4, Float32)
        for j in cutlass.range_constexpr(4):
            value = fma(rates[1], step[j], old[j] * rates[0])
            if cutlass.const_expr(self.settle):
                value = fma(rates[2 + self.group], correction[j], value)
            values[j] = value
        write_f4(w, i, values)
        store_bf4(model, i, values)
        record_peak(values, peaks, i)
