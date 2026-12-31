"""SM120 MXFP8 attention. All tile coordinates are sequence-local."""

import hashlib
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

# CuTe snapshots its target on import, including during offline compilation.
os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

import cutlass
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
    torch.float32: Float32,
    torch.int32: Int32,
    torch.uint8: Uint8,
    torch.uint16: Uint16,
    torch.uint32: Uint32,
}


@dataclass(frozen=True)
class Compiler:
    """Restricted to scheduling and resource controls. Arithmetic flags stay fixed."""

    opt: int = 3
    ptxas: int = 3
    registers: int = 0

    def options(self):
        flags = [f"-O{self.ptxas}"]
        if self.registers:
            flags.extend((f"--maxrregcount={self.registers}", "--override-directive-values"))
        return f"--enable-tvm-ffi --opt-level {self.opt} --ptxas-options '{' '.join(flags)}'"


# Override the launch directive as well. Otherwise the assembler can
# ignore a requested register limit on kernels with a fixed .reqntid.
COMPILERS = (
    Compiler(),
    Compiler(ptxas=2),
    Compiler(registers=224),
    Compiler(registers=192),
    Compiler(registers=96),
    Compiler(opt=2),
)


@lru_cache(maxsize=1)
def _source_digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _strided_inputs(op):
    if isinstance(op, Pack) and op.inference:
        return 2  # K, V
    return int(isinstance(op, Forward) and op.inference_scale is not None)  # Q


@lru_cache(maxsize=128)
def _compile(op, types, device):
    # Symbolic vector lengths and runtime launch bounds allow consecutive
    # ragged batches to reuse one compiled kernel.
    args = tuple(
        cute.runtime.make_fake_tensor(t, (cute.sym_int(),), stride=(1,), assumed_align=t.width // 8)
        for t in types
    )
    n = _strided_inputs(op)
    if n:
        # SDPA can supply BHSD, BSHD or interleaved projection views. Keep
        # the three outer strides dynamic, including across ragged batches.
        # Q/K/V may have different sequence lengths, layouts and head counts.
        def operand():
            return cute.runtime.make_fake_tensor(
                BFloat16, tuple(cute.sym_int() for _ in range(4)),
                stride=(cute.sym_int(), cute.sym_int(), cute.sym_int(), 1), assumed_align=8,
            )
        args = tuple(operand() for _ in range(n)) + args[n:]
    # Reuse FA4's locked, atomic object store. Only an explicitly configured
    # trusted directory holds executable modules. Winner JSON is separate.
    cache = None
    directory = os.environ.get("RTX_MXFP8_CUTE_CACHE_DIR")
    if directory:
        from .._fa4.cache_utils import JITPersistentCache, _compute_source_fingerprint

        key = (
            _source_digest(),
            _compute_source_fingerprint(),
            torch.__version__,
            torch.version.cuda,
            torch.cuda.get_device_capability(device),
            op,
            tuple(str(t) for t in types),
            COMPILERS[op.compiler].options(),
        )
        try:
            cache = JITPersistentCache(Path(directory))
            fn = cache.get(key)
            if fn is not None:
                return fn
        except (OSError, TimeoutError):
            cache = None
    fn = cute.compile(
        op,
        args[0],
        args[1:],
        Int32(1),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=COMPILERS[op.compiler].options(),
    )

    if cache is not None:
        try:
            cache[key] = fn
        except (OSError, TimeoutError):
            pass
    return fn


def launch(op, tokens, bound, batch, *args):
    if isinstance(op, (Forward, Backward)):
        if isinstance(op, Forward) and op.persistent:
            op = replace(op, persistent=torch.cuda.get_device_properties(args[0].device).multi_processor_count)
        # A four-sequence raster has no spare programs. Legalize it before
        # constructing the grid, including calls made with an explicit plan.
        if op.raster == 4 and batch % 4:
            op = replace(op, raster=1)
        if isinstance(op, Backward) and op.raster == 3 and batch % 3:
            op = replace(op, raster=2)
        if isinstance(op, Backward) and (op.group not in (1, 2, 4) or op.hq % (op.hk * op.group)):
            raise ValueError("a CTA cannot span unrelated KV heads")
        tile = op.warps * (op.rows if isinstance(op, Forward) else 16)
        # Under the packed contract, equality proves every sequence fills its slot.
        if not op.cross and tokens == batch * bound and bound % max(64, tile) == 0:
            op = replace(op, full=True)
            # Full tiles begin on even tokens. Sliced FP32 buffers can
            # still violate the alignment required by ld.global.v2.
            if (
                isinstance(op, Backward)
                and op.prefetch_stats
                and (op.d != 64 or any(args[i].data_ptr() % 8 for i in (7, 8, 11)))
            ):
                op = replace(op, prefetch_stats=False)
        if isinstance(op, Backward) and op.ragged_stats:
            # Each lane caches one 32-token square. Never wrap a shuffle
            # index when an explicit plan is used outside the tuned family.
            if (
                bound > 1024 or op.cross or op.causal
                or op.mode or op.hk != op.hq or op.stage_stats
                or (op.d, op.group, op.warps, op.stages) != (64, 1, 8, 2)
            ):
                op = replace(op, ragged_stats=False)
            elif op.prefetch_stats:
                op = replace(op, prefetch_stats=False)
        if isinstance(op, Backward) and op.stage_stats:  # noqa: SIM102
            # The staged plan issues 16-byte copies and executes exactly
            # sixteen 32-token iterations. Fall back for explicit plans
            # on partial, shifted, differently shaped or sliced inputs.
            if not (
                op.full
                and not op.cross
                and not op.causal
                and op.window == (-1, -1)
                and op.mode == 0
                and (op.d, op.group, op.warps, op.stages) == (64, 1, 8, 2)
                and bound == 512
                and (op.hq, op.hk, batch) in ((12, 12, 30), (12, 12, 60), (16, 16, 50))
                and tokens == batch * bound
                and all(args[i].data_ptr() % 16 == 0 for i in (7, 8, 11))
            ):
                if op.hq == 16:
                    op = replace(op, stage_stats=False, reload_mask=1, raster=0, compiler=0)
                else:
                    op = replace(op, stage_stats=False, reload_mask=1)
    with torch.cuda.device(args[0].device):
        fn = _compile(op, tuple(_DTYPES[x.dtype] for x in args), args[0].device.index)
        n = _strided_inputs(op)
        tensors = (*args[:n], *(x.view(-1) for x in args[n:]))
        fn(tensors[0], tensors[1:], tokens, bound, batch)


@cute.jit
def _store_pair(dst, idx, a, b):
    # MMA accumulators own adjacent columns. Round both lanes in one instruction.
    packed = nvvm.inline_ptx_hl(
        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint32], read_only_args=[b, a]
    )
    nvvm.inline_ptx_hl("st.global.b32 [{$r0}], {$r1};", read_only_args=[dst.iterator + idx, packed])


@cute.jit
def _encode(a, b, native: cutlass.Constexpr = False):
    if cutlass.const_expr(native):
        return nvvm.cvt_f32x2_to_f8x2(
            b, a, cutlass.Float8E4M3FN, rnd=nvvm.FPRoundingMode.RN, sat=nvvm.SaturationMode.SATFINITE
        ).bitcast(Uint16)
    return nvvm.inline_ptx_hl(
        "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Uint16], read_only_args=[b, a]
    )


@cute.jit
def _decode(pair, native: cutlass.Constexpr = False):
    if cutlass.const_expr(native):
        bits = nvvm.cvt_e4m3x2_to_bf16x2(pair.bitcast(cutlass.Int16))
        return Float32(Uint16(bits).bitcast(BFloat16)), Float32(Uint16(bits >> 16).bitcast(BFloat16))
    bits = nvvm.inline_ptx_hl(
        "cvt.rn.f16x2.e4m3x2 {$w0}, {$r0};", write_only_types=[Uint32], read_only_args=[pair]
    )
    return Float32(Uint16(bits).bitcast(Float16)), Float32(Uint16(bits >> 16).bitcast(Float16))


@cute.jit
def _scale(peak):
    code = cutlass.max((peak >> 23) - 8 + Int32((peak & 0x7FFFFF) > 0x600000), 1)
    if peak == 0:
        code = Int32(127)
    inv = ((Int32(254) - code) << 23).bitcast(Float32)
    if peak > 0x7F800000:
        code = Int32(255)
        inv = Float32(float("nan"))
    return code, inv


@cute.jit
def _warp_max(x):
    return nvvm.redux_sync(x, nvvm.ReductionKind.MAX, Int32(-1))


@cute.jit
def _sum(x, lanes: cutlass.Constexpr):
    for i in cutlass.range_constexpr(lanes.bit_length() - 1):
        x = x + cute.arch.shuffle_sync_bfly(x, 1 << i)
    return x


@cute.jit
def _exp(x):
    return cute.math.exp2(x * 1.4426950408889634, fastmath=True)


@cute.jit
def _bf4(x, idx):
    a, b = nvvm.inline_ptx_hl(
        "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
        write_only_types=[Uint32, Uint32],
        read_only_args=[x.iterator + idx],
    )
    return (
        Float32(Uint16(a).bitcast(BFloat16)),
        Float32(Uint16(a >> 16).bitcast(BFloat16)),
        Float32(Uint16(b).bitcast(BFloat16)),
        Float32(Uint16(b >> 16).bitcast(BFloat16)),
    )


@cute.jit
def _fp4(x, idx):
    return nvvm.inline_ptx_hl(
        "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[x.iterator + idx],
    )


@dataclass(frozen=True)
class Pack:
    heads: int
    d: int
    stride: int
    warps: int
    fit: bool = False
    rotary: bool = False
    query: bool = False
    eps: float = 1e-6
    grad: bool = False
    compiler: int = 0
    interleave: bool = False
    bf16_decode: bool = False
    native_encode: bool = False
    inference: bool = False
    dense: bool = False

    @cute.jit
    def __call__(self, x, args, t: Int32, bound: Int32, batch: Int32, stream):
        if cutlass.const_expr(self.inference):
            self.kv((x, *args), bound).launch(
                grid=(cute.ceil_div(bound, 32), self.heads * 2, batch), block=(self.warps * 32, 1, 1), stream=stream
            )
            return
        grid = (cute.ceil_div(bound, 32), self.heads, batch)
        if cutlass.const_expr(self.interleave):
            grid = (self.heads, cute.ceil_div(bound, 32), batch)
        self.kernel((x, *args), t, bound).launch(grid=grid, block=(self.warps * 32, 1, 1), stream=stream)

    @cute.kernel
    def kv(self, args, nk: Int32):
        k, v, cuk, kd, ks, vd, vs = args
        block, h, b = cute.arch.block_idx()
        if h < self.heads:
            self.pack_tile((k, cuk, kd, ks), nk, nk, b, block, h, True)
        else:
            self.pack_tile((v, cuk, vd, vs), nk, nk, b, block, h - self.heads, False)

    @cute.kernel
    def kernel(self, args, t: Int32, bound: Int32):
        block, h, b = cute.arch.block_idx()
        if cutlass.const_expr(self.interleave):
            block, h = h, block
        self.pack_tile(args, t, bound, b, block, h, False)

    @cute.jit
    def pack_tile(self, args, t: Int32, bound: Int32, b: Int32, block: Int32, h: Int32,
                  feature: cutlass.Constexpr):
        x, cu, data, codes = args[:4]
        if cutlass.const_expr(self.dense):
            start, end = b * bound + block * 32, (b + 1) * bound
        else:
            start, end = cu[b] + block * 32, cu[b + 1]
        if start < end:
            tid = cute.arch.thread_idx()[0]
            warp = tid // 32
            lanes = cutlass.const_expr(self.warps)
            width = cutlass.const_expr(32 // lanes)
            groups = cutlass.const_expr(self.d // 32)
            half = cutlass.const_expr(self.d // 2)
            token = start + tid // lanes
            member = tid % lanes
            row = token * self.heads + h
            if cutlass.const_expr(self.inference):
                # K/V codes and payload share a head-major layout. Each
                # query panel streams consecutive keys from just one head.
                row = h * (codes.shape[0] // (groups * self.heads)) + token
            valid = token < end
            values = cute.make_rmem_tensor((groups, width), Float32)
            values.fill(0.0)
            if valid:
                offset = token * self.stride + h * self.d
                if cutlass.const_expr(self.inference):
                    offset = token * x.stride[1] + h * x.stride[2]
                    if cutlass.const_expr(self.dense):
                        offset = b * x.stride[0] + (token - b * bound) * x.stride[1] + h * x.stride[2]
                for i in cutlass.range_constexpr(groups):
                    for j in cutlass.range_constexpr(0, width, 4):
                        col = i * 32 + member * width + j
                        words = _bf4(x, offset + col)
                        for l in cutlass.range_constexpr(4):
                            values[i, j + l] = words[l]
            if cutlass.const_expr(self.rotary):
                w, sin, cos, rstd = args[4:8]
                ss = Float32(0.0)
                for i in cutlass.range_constexpr(groups):
                    for j in cutlass.range_constexpr(width):
                        ss += values[i, j] * values[i, j]
                inv_rms = cute.math.rsqrt(_sum(ss, lanes) * (1.0 / self.d) + self.eps, fastmath=True)
                gain = Float32(1.0)
                if cutlass.const_expr(self.query):
                    gain = _exp(args[8][h])
                if valid:
                    if member == 0:
                        rstd[row] = inv_rms
                    for i in cutlass.range_constexpr(groups // 2):
                        for j in cutlass.range_constexpr(0, width, 4):
                            col = i * 32 + member * width + j
                            pos = token * half + col
                            sn, cs = _fp4(sin, pos), _fp4(cos, pos)
                            wl, wh = _fp4(w, col), _fp4(w, col + half)
                            for l in cutlass.range_constexpr(4):
                                a = values[i, j + l] * inv_rms * (wl[l] * gain)
                                z = values[i + groups // 2, j + l] * inv_rms * (wh[l] * gain)
                                values[i, j + l] = a * cs[l] - z * sn[l]
                                values[i + groups // 2, j + l] = z * cs[l] + a * sn[l]
            peaks = cute.make_rmem_tensor((groups,), Int32)
            if cutlass.const_expr(not feature):
                sm = cutlass.memory.SmemAllocator().allocate_tensor(Int32, cute.make_layout((groups, self.warps)))
            for i in cutlass.range_constexpr(groups):
                peak = Int32(0)
                for j in cutlass.range_constexpr(width):
                    peak = cutlass.max(peak, values[i, j].bitcast(Int32) & 0x7FFFFFFF)
                if cutlass.const_expr(feature):
                    # Inference Q/K scale each token independently. V still
                    # reduces the entire sequence-local 32 x 32 square.
                    for j in cutlass.range_constexpr(lanes.bit_length() - 1):
                        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1 << j))
                    peaks[i] = peak
                else:
                    peak = _warp_max(peak)
                    if tid % 32 == 0:
                        sm[i, warp] = peak
            if cutlass.const_expr(not feature):
                cute.arch.sync_threads()
                for i in cutlass.range_constexpr(groups):
                    peak = sm[i, 0]
                    for widx in cutlass.range_constexpr(1, self.warps):
                        peak = cutlass.max(peak, sm[i, widx])
                    peaks[i] = peak
            dot, norm = Float32(0.0), Float32(0.0)
            for i in cutlass.range_constexpr(groups):
                peak = peaks[i]
                code, inv = _scale(peak)
                if cutlass.const_expr(not self.rotary and not self.grad):  # noqa: SIM102
                    # The standalone Triton packer uses minimum scale for an all-zero square.
                    if peak == 0:
                        code = Int32(1)
                scale = (code << 23).bitcast(Float32)
                if valid:
                    if member == 0:
                        codes[row * groups + i] = Uint8(code)
                    for j in cutlass.range_constexpr(0, width, 4):
                        idx = row * self.d + i * 32 + member * width + j
                        if cutlass.const_expr(self.grad):
                            outs = _bf4(args[4], idx)
                            nvvm.inline_ptx_hl(
                                "st.global.v4.b32 [{$r0}], { 0, 0, 0, 0 };",
                                read_only_args=[args[6].iterator + idx],
                            )
                        word = Uint32(0)
                        for l in cutlass.range_constexpr(0, 4, 2):
                            a, z = values[i, j + l], values[i, j + l + 1]
                            pair = _encode(a * inv, z * inv, self.native_encode)
                            word |= Uint32(pair) << (8 * l)
                            if cutlass.const_expr(self.fit or self.grad):
                                u, v = _decode(pair, self.bf16_decode)
                                u, v = u * scale, v * scale
                                if cutlass.const_expr(self.grad):
                                    a, z = outs[l], outs[l + 1]
                                else:
                                    norm += u * u + v * v
                                dot += a * u + z * v
                        nvvm.inline_ptx_hl(
                            "st.global.b32 [{$r0}], {$r1};", read_only_args=[data.iterator + idx, word]
                        )
            if cutlass.const_expr(self.fit or self.grad):
                dot = _sum(dot, lanes)
                norm = _sum(norm, lanes)
                if valid and member == 0:
                    if cutlass.const_expr(self.fit):
                        fit = Float32(1.0)
                        if norm > 0.0:
                            fit = dot / norm
                        args[-1][row] = Float16(fit)
                    else:
                        args[5][h * t + token] = dot


@cute.jit
def _mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, sa, sb):
    return nvvm.inline_ptx_hl(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{ {$w0}, {$w1}, {$w2}, {$w3} }, { {$r0}, {$r1}, {$r2}, {$r3} }, { {$r4}, {$r5} }, "
        "{ {$r6}, {$r7}, {$r8}, {$r9} }, {$r10}, { 0, 0 }, {$r11}, { 0, 0 };",
        write_only_types=[Float32] * 4,
        read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, sa, sb],
    )


@cute.jit
def _gemm(a, b, sa, sb, c, feature: cutlass.Constexpr = False):
    # Feature-scaled QK supplies a scale for each row of the MMA via
    # the quad selectors. Square operands reuse one per 32 x 32 block.
    for k in cutlass.range_constexpr(a.shape[1] // 2):
        for i in cutlass.range_constexpr(0, c.shape[0], 2):
            for j in cutlass.range_constexpr(c.shape[1]):
                c[i, j, 0], c[i, j, 1], c[i + 1, j, 0], c[i + 1, j, 1] = _mma(
                    a[i, k * 2],
                    a[i + 1, k * 2],
                    a[i, k * 2 + 1],
                    a[i + 1, k * 2 + 1],
                    b[j, k * 2],
                    b[j, k * 2 + 1],
                    c[i, j, 0],
                    c[i, j, 1],
                    c[i + 1, j, 0],
                    c[i + 1, j, 1],
                    sa[i // 2 if cutlass.const_expr(feature) else i // 4, k],
                    sb[j if cutlass.const_expr(feature) else j // 4, k],
                )


@cute.jit
def _compress(x, factor, local: cutlass.Constexpr = False):
    # A quad holds two adjacent scores per lane. Gather pairs of lanes
    # into the four-byte K fragment without a shared-memory round trip.
    result = cute.make_rmem_tensor((x.shape[0], x.shape[1] // 2), Uint32)
    lane = cute.arch.lane_idx()
    src = lane // 4 * 4 + (lane % 2) * 2
    mask = Int32(0x5410) + (lane % 4 // 2) * 0x2222
    for i in cutlass.range_constexpr(x.shape[0]):
        for j in cutlass.range_constexpr(0, x.shape[1], 2):
            lo = _encode(x[i, j, 0] * factor, x[i, j, 1] * factor)
            hi = _encode(x[i, j + 1, 0] * factor, x[i, j + 1, 1] * factor)
            word = Uint32(lo) | (Uint32(hi) << 16)
            if cutlass.const_expr(local):
                result[i, j // 2] = word
            else:
                a = cute.arch.shuffle_sync(word, src)
                b = cute.arch.shuffle_sync(word, src + 1)
                result[i, j // 2] = nvvm.inline_ptx_hl(
                    "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};", write_only_types=[Uint32], read_only_args=[a, b, mask]
                )
    return result


@cute.jit
def _address(row, col, cols: cutlass.Constexpr):
    # XOR the 16-byte vector index within each 128-byte shared line.
    return ((row * (cols // 16) + col) ^ ((row // (128 // cols)) % 8)) * 4


@cute.jit
def _stage(
    x,
    sm,
    base,
    start,
    end,
    h,
    heads: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    d: cutlass.Constexpr,
    warps: cutlass.Constexpr,
    full: cutlass.Constexpr = False,
    local: cutlass.Constexpr = False,
    head_major: cutlass.Constexpr = False,
):
    tid = cute.arch.thread_idx()[0]
    for i in cutlass.range_constexpr(0, rows * (d // 16), 32 * warps):
        vec = tid + i
        if vec < rows * (d // 16):
            r = vec // (d // 16)
            col = vec % (d // 16)
            dst = sm.iterator + base + _address(r, col, d)
            if cutlass.const_expr(local):
                # P's lane j holds columns 2j, 2j+1, 2j+8, 2j+9. Read V
                # in the matching order within each 16-token half-square.
                r = (r & ~15) | ((r & 12) >> 1) | ((r & 2) << 2) | (r & 1)
            if cutlass.const_expr(head_major):
                src = x.iterator + (h * (x.shape[0] // (heads * d)) + start + r) * d + col * 16
            else:
                src = x.iterator + ((start + r) * heads + h) * d + col * 16
            if cutlass.const_expr(full):
                nvvm.inline_ptx_hl(
                    "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;", read_only_args=[dst.toint(), src]
                )
            else:
                n = Int32(start + r < end) * 16
                nvvm.inline_ptx_hl(
                    "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
                    read_only_args=[dst.toint(), src, n],
                )


@cute.jit
def _paired_row(i):
    # Each lane packs adjacent pairs from two 8-column MMA fragments.
    # The two 16-row halves stay inside the original 32-token scale group.
    return (i & 17) | ((i & 12) >> 1) | ((i & 2) << 2)


@cute.jit
def _fragment(
    sm,
    base,
    rows: cutlass.Constexpr,
    d: cutlass.Constexpr,
    transpose: cutlass.Constexpr,
    offset=0,
    stride: cutlass.Constexpr = 0,
    local_pairs: cutlass.Constexpr = False,
):
    lane = cute.arch.lane_idx()
    if cutlass.const_expr(local_pairs):
        lane = _paired_row(lane)
    height = cutlass.const_expr(d if transpose else rows)
    width = cutlass.const_expr(rows if transpose else d)
    x = cute.make_rmem_tensor((height // 8, width // 16), Uint32)
    for i in cutlass.range_constexpr(0, height, 16):
        for j in cutlass.range_constexpr(0, width, 32):
            if cutlass.const_expr(transpose):
                addr = _address(j + lane, offset + i // 16, stride if stride else d)
                a, b, c, e = nvvm.inline_ptx_hl(
                    "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[(sm.iterator + base + addr).toint()],
                )
            else:
                addr = _address(i + lane % 16, j // 16 + lane // 16, d)
                a, b, c, e = nvvm.inline_ptx_hl(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[(sm.iterator + base + addr).toint()],
                )
            x[i // 8, j // 16] = a
            x[i // 8 + 1, j // 16] = b
            x[i // 8, j // 16 + 1] = c
            x[i // 8 + 1, j // 16 + 1] = e
    return x


@cute.jit
def _codes(s, start, end, h, heads: cutlass.Constexpr, rows: cutlass.Constexpr, d: cutlass.Constexpr):
    codes = cute.make_rmem_tensor(((rows + 31) // 32, d // 32), Int32)
    for i in cutlass.range_constexpr((rows + 31) // 32):
        # A masked square has zero payload. Clamp its scale read to a valid token.
        token = cutlass.min(start + i * 32, end - 1)
        for j in cutlass.range_constexpr(d // 32):
            codes[i, j] = Int32(s[(token * heads + h) * (d // 32) + j])
    return codes


@cute.jit
def _query_mx(q, b, h, row, end, first, rows: cutlass.Constexpr, d: cutlass.Constexpr,
              dense: cutlass.Constexpr):
    # Four lanes own one row, two groups of four BF16 values per lane.
    # The first two lanes supply scales for rows r and r+8 to m16n8k32.
    lane = cute.arch.lane_idx()
    a = cute.make_rmem_tensor((rows // 8, d // 16), Uint32)
    scales = cute.make_rmem_tensor((rows // 16, d // 32), Int32)
    for i in cutlass.range_constexpr(rows // 8):
        token = cutlass.min(row + lane // 4 + i * 8, end - 1)
        src = token * q.stride[1] + h * q.stride[2]
        if cutlass.const_expr(dense):
            src = b * q.stride[0] + (token - first) * q.stride[1] + h * q.stride[2]
        for group in cutlass.range_constexpr(d // 32):
            peak = Int32(0)
            x = cute.make_rmem_tensor((2, 4), Float32)
            for j in cutlass.range_constexpr(2):
                vals = _bf4(q, src + group * 32 + j * 16 + lane % 4 * 4)
                for l in cutlass.range_constexpr(4):
                    x[j, l] = vals[l]
                    peak = cutlass.max(peak, vals[l].bitcast(Int32) & 0x7FFFFFFF)
            peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
            peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 2))
            code, factor = _scale(peak)
            if cutlass.const_expr(i % 2 == 0):
                scales[i // 2, group] = code
            else:
                if lane % 2 == 1:
                    scales[i // 2, group] = code
            for j in cutlass.range_constexpr(2):
                lo = _encode(x[j, 0] * factor, x[j, 1] * factor)
                hi = _encode(x[j, 2] * factor, x[j, 3] * factor)
                a[i, group * 2 + j] = Uint32(lo) | (Uint32(hi) << 16)
    return a, scales


@cute.jit
def _kv_codes(s, start, end, h, heads: cutlass.Constexpr, d: cutlass.Constexpr, value: cutlass.Constexpr):
    # For K, lane zero in each quad selects the scale for its column.
    # For V, every lane uses the same two 32-token square scales.
    offset = cute.arch.lane_idx() // 4
    step = cutlass.const_expr(32 if value else 8)
    if cutlass.const_expr(value):
        offset = Int32(0)
    codes = cute.make_rmem_tensor((64 // step, d // 32), Int32)
    for i in cutlass.range_constexpr(64 // step):
        token = cutlass.min(start + i * step + offset, end - 1)
        word = Uint32(s[h * (s.shape[0] // heads) + token])
        for j in cutlass.range_constexpr(d // 32):
            codes[i, j] = Int32((word >> (8 * j)) & 255)
    return codes


@cute.jit
def _transpose(s):
    result = cute.make_rmem_tensor((s.shape[1], s.shape[0]), Int32)
    for i in cutlass.range_constexpr(s.shape[0]):
        for j in cutlass.range_constexpr(s.shape[1]):
            result[j, i] = s[i, j]
    return result


@cute.jit
def _stage_pair(
    k,
    v,
    sm,
    slot,
    start,
    end,
    h,
    heads: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    d: cutlass.Constexpr,
    warps: cutlass.Constexpr,
    full: cutlass.Constexpr = False,
    local: cutlass.Constexpr = False,
):
    base = slot * (rows * d // 2)
    if start < end:
        _stage(k, sm, base, start, end, h, heads, rows, d, warps, full, False, local)
        _stage(v, sm, base + rows * d // 4, start, end, h, heads, rows, d, warps, full, local, local)
    cute.arch.cp_async_commit_group()


@cute.jit
def _window_mask(scores, center, col, rows: cutlass.Constexpr, cols: cutlass.Constexpr,
                 left: cutlass.Constexpr, right: cutlass.Constexpr):
    # Warp owns rows x cols. Lane (4*r+c) owns rows r+8*i, columns 2*c+8*j+{0,1}.
    # Reverse the window when replaying K @ Q.T. Interior warps skip all predicates.
    lane = cute.arch.lane_idx()
    low = cutlass.const_expr(left if left >= 0 else 1 << 29)
    high = cutlass.const_expr(right if right >= 0 else 1 << 29)
    offset = col - center
    if offset < rows - 1 - low or offset + cols - 1 > high:
        base = offset + lane % 4 * 2 - lane // 4
        for i in cutlass.range_constexpr(rows // 8):
            for j in cutlass.range_constexpr(cols // 8):
                for l in cutlass.range_constexpr(2):
                    distance = base + (j - i) * 8 + l
                    if distance < -low or distance > high:
                        scores[i, j, l] = Float32(float("-inf"))


@dataclass(frozen=True)
class Forward:
    hk: int
    d: int
    causal: bool
    mode: int
    warps: int = 4
    stages: int = 2
    rows: int = 16
    compiler: int = 0
    full: bool = False
    defer_value: bool = False
    prefetch: bool = True
    raster: int = 0  # Tile first, costliest tile first (1) or four sequences at once (4).

    cross: bool = False
    hq: int = 8
    packed_output: bool = False
    persistent: int = 0
    inference_scale: float | None = None
    dense: bool = False
    write_lse: bool = False
    window: tuple[int, int] = (-1, -1)

    @cute.jit
    def __call__(self, x, args, t: Int32, bound: Int32, batch: Int32, stream):
        tiles = cute.ceil_div(bound, self.warps * self.rows)
        if cutlass.const_expr(self.persistent > 0):
            self.persistent_kernel((x, *args), t, bound, batch).launch(
                grid=(self.persistent, 1, 1), block=(self.warps * 32, 1, 1), stream=stream
            )
            return
        grid = (tiles, self.hq, batch)
        if cutlass.const_expr(self.raster == 1):
            grid = (self.hq, batch, tiles)
        if cutlass.const_expr(self.raster == 4):
            group = cutlass.const_expr(4)
            grid = (group * self.hq, tiles, cute.ceil_div(batch, group))
        self.kernel((x, *args), t, bound).launch(
            grid=grid,
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def persistent_kernel(self, args, t: Int32, bound: Int32, batch: Int32):
        # Grid-stride over independent Q panels. Iterate expensive causal
        # panels first, without changing the KV order within any panel.
        tiles = cute.ceil_div(bound, self.warps * self.rows)
        start = cute.arch.block_idx()[0]
        for idx in cutlass.range(start, tiles * batch * self.hq, self.persistent, unroll=1):
            seq = idx // self.hq
            self.panel(args, t, bound, tiles - 1 - seq // batch, idx % self.hq, seq % batch)
            # panel drains all async copies. No warp may reuse the staging
            # buffer while a peer is completing the preceding panel.
            cute.arch.sync_threads()

    @cute.kernel
    def kernel(self, args, t: Int32, bound: Int32):
        block, h, b = cute.arch.block_idx()
        tiles = cute.ceil_div(bound, self.warps * self.rows)
        if cutlass.const_expr(self.raster == 1):
            h, b, panel = cute.arch.block_idx()
            block = tiles - 1 - panel
        if cutlass.const_expr(self.raster == 4):
            flat, panel, group_id = cute.arch.block_idx()
            h = flat % self.hq
            b = group_id * 4 + flat // self.hq
            block = tiles - 1 - panel
        self.panel(args, t, bound, block, h, b)

    @cute.jit
    def panel(self, args, t: Int32, bound: Int32, block: Int32, h: Int32, b: Int32):
        # Inference uses slot 1 for KV offsets because Q is packed in registers.
        q, qs, k, ks, v, vs, cu, out = args[:8]
        # The default D64 scale is an exact power of two. Keep maxima in
        # dot-product units, fold 1/8 into exp2, and restore natural-log LSE.
        paired = cutlass.const_expr(self.inference_scale == 0.125)
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        m = cutlass.const_expr(self.warps * self.rows)
        d = cutlass.const_expr(self.d)
        if cutlass.const_expr(self.full or self.dense):
            first, end = b * bound, (b + 1) * bound
        else:
            first, end = cu[b], cu[b + 1]
        q_first, q_end = first, end
        start = first + block * m
        if cutlass.const_expr(self.cross):
            memory = args[1] if cutlass.const_expr(self.inference_scale is not None) else args[-1]
            first, end = memory[b], memory[b + 1]
        shift = end - q_end
        kh = h // (self.hq // self.hk)
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout((self.stages * 32 * d,)), byte_alignment=128
        )
        if start < q_end:
            row = start + warp * self.rows
            if cutlass.const_expr(self.inference_scale is not None):
                a, sq = _query_mx(q, b, h, row, q_end, q_first, self.rows, d, self.dense)
            else:
                _stage(q, sm, 0, start, q_end, h, self.hq, m, d, self.warps, self.full)
                cute.arch.cp_async_commit_group()
                sq = _codes(qs, row, q_end, h, self.hq, self.rows, d)
            gq = cute.make_rmem_tensor((self.rows // 8,), Float32)
            gq.fill(1.0)
            for i in cutlass.range_constexpr(self.rows // 8):
                if cutlass.const_expr(self.mode == 2):
                    gq[i] = Float32(args[11][cutlass.min(row + lane // 4 + i * 8, end - 1) * self.hq + h])
            if cutlass.const_expr(self.inference_scale is None):
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                a = _fragment(sm, warp * (self.rows * d // 4), self.rows, d, False)
                cute.arch.sync_threads()
            # Preserve the sequence origin of every 64-key panel. The prologue
            # and each refill use the same clipped range and commit count.
            begin, stop = first, end
            windowed = cutlass.const_expr(self.window != (-1, -1))
            if cutlass.const_expr(windowed):
                if cutlass.const_expr(self.window[0] >= 0):
                    skip = cutlass.max(0, start + shift - self.window[0] - first)
                    begin = first + (skip // 64) * 64
                if cutlass.const_expr(self.window[1] >= 0):
                    stop = cutlass.max(begin, cutlass.min(end, start + m + shift + self.window[1]))
            elif cutlass.const_expr(self.causal):
                stop = cutlass.max(first, cutlass.min(end, start + m + shift))
            # Predicating the speculative refill avoids fetching up to two
            # whole K/V panels beyond the window. Keep the final panel intact.
            if cutlass.const_expr(windowed):
                end = cutlass.min(end, begin + cute.ceil_div(stop - begin, 64) * 64)
            local = cutlass.const_expr(self.inference_scale is not None)
            for z in cutlass.range_constexpr(self.stages - 1):
                _stage_pair(k, v, sm, z, begin + z * 64, end, kh, self.hk, 64, d, self.warps, self.full, local)
            maximum = cute.make_rmem_tensor((self.rows // 8,), Float32)
            maximum.fill(float("-inf"))
            denom = cute.make_rmem_tensor((self.rows // 8,), Float32)
            denom.fill(0.0)
            acc = cute.make_rmem_tensor((self.rows // 8, d // 8, 2), Float32)
            acc.fill(0.0)
            for tile in cutlass.range(cute.ceil_div(stop - begin, 64), unroll=1):
                col = begin + tile * 64
                new = tile + self.stages - 1
                _stage_pair(
                    k,
                    v,
                    sm,
                    new % self.stages,
                    begin + new * 64,
                    end,
                    kh,
                    self.hk,
                    64,
                    d,
                    self.warps,
                    self.full,
                    local,
                )
                if cutlass.const_expr(self.mode > 0 and self.prefetch):
                    # Each lane fetches one adjacent pair for the entire warp
                    # before the async wait. Reuse its bits across all query rows.
                    tok = col + lane * 2
                    if cutlass.const_expr(not self.full):
                        tok = cutlass.min(tok, end - 1)
                    nxt = tok + 1 if cutlass.const_expr(self.full) else cutlass.min(tok + 1, end - 1)
                    lo = args[10][tok * self.hk + kh]
                    hi = args[10][nxt * self.hk + kh]
                    if cutlass.const_expr(d == 64):
                        pair = Uint32(lo.bitcast(Uint16)) | (Uint32(hi.bitcast(Uint16)) << 16)
                    else:
                        left, right = Float32(lo), Float32(hi)
                if cutlass.const_expr(self.inference_scale is not None):
                    sk = _kv_codes(ks, col, end, kh, self.hk, d, False)
                    sv = _transpose(_kv_codes(vs, col, end, kh, self.hk, d, True))
                else:
                    sk = _codes(ks, col, end, kh, self.hk, 64, d)
                    sv = _transpose(_codes(vs, col, end, kh, self.hk, 64, d))
                base = (tile % self.stages) * 32 * d
                cute.arch.cp_async_wait_group(self.stages - 1)
                cute.arch.sync_threads()
                keys = _fragment(sm, base, 64, d, False)
                scores = cute.make_rmem_tensor((self.rows // 8, 8, 2), Float32)
                scores.fill(0.0)
                _gemm(a, keys, sq, sk, scores, self.inference_scale is not None)
                if cutlass.const_expr(not self.defer_value):
                    vals = _fragment(sm, base + 16 * d, 64, d, True)
                    cute.arch.sync_threads()
                key_scale = cute.make_rmem_tensor((8, 2), Float32)
                for j in cutlass.range_constexpr(8):
                    for l in cutlass.range_constexpr(2):
                        token = col + j * 8 + lane % 4 * 2 + l
                        scale = Float32(d**-0.5)
                        if cutlass.const_expr(paired):
                            scale = Float32(1.0)
                        elif cutlass.const_expr(self.inference_scale is not None):
                            scale = Float32(self.inference_scale)
                        if cutlass.const_expr(self.mode > 0):
                            if cutlass.const_expr(self.prefetch and d == 64):
                                word = cute.arch.shuffle_sync(pair, j * 4 + lane % 4)
                                gk = Float32(Uint16(word >> (l * 16)).bitcast(Float16))
                            elif cutlass.const_expr(self.prefetch and d == 128):
                                gk = cute.arch.shuffle_sync(
                                    left if cutlass.const_expr(l == 0) else right, j * 4 + lane % 4
                                )
                            else:
                                gk = Float32(
                                    args[10][
                                        (
                                            token
                                            if cutlass.const_expr(self.full)
                                            else cutlass.min(token, end - 1)
                                        )
                                        * self.hk
                                        + kh
                                    ]
                                )
                            if cutlass.const_expr(d == 64):
                                scale *= gk
                            else:
                                scale = gk
                                for i in cutlass.range_constexpr(self.rows // 8):
                                    scores[i, j, l] *= d**-0.5
                        key_scale[j, l] = scale
                if cutlass.const_expr(windowed):
                    _window_mask(scores, row + shift, col, self.rows, 64, self.window[0], self.window[1])
                if not self.full and col + 64 > end:
                    for j in cutlass.range_constexpr(8):
                        for l in cutlass.range_constexpr(2):
                            if col + j * 8 + lane % 4 * 2 + l >= end:
                                for i in cutlass.range_constexpr(self.rows // 8):
                                    scores[i, j, l] = Float32(float("-inf"))
                for i in cutlass.range_constexpr(self.rows // 8):
                    high = maximum[i]
                    for j in cutlass.range_constexpr(8):
                        for l in cutlass.range_constexpr(2):
                            token = col + j * 8 + lane % 4 * 2 + l
                            s = scores[i, j, l] * key_scale[j, l] * gq[i]
                            if cutlass.const_expr(self.causal and not windowed):  # noqa: SIM102
                                if token > row + i * 8 + lane // 4 + shift:
                                    s = Float32(float("-inf"))
                            scores[i, j, l] = s
                            if cutlass.const_expr(local):
                                high = cute.arch.fmax(high, s)
                            else:
                                high = cutlass.max(high, s)
                    for delta in cutlass.range_constexpr(2):
                        peer = cute.arch.shuffle_sync_bfly(high, 1 << delta)
                        if cutlass.const_expr(local):
                            high = cute.arch.fmax(high, peer)
                        else:
                            high = cutlass.max(high, peer)
                    # A row may have no keys yet, even for self-attention.
                    # Use a finite exponent center but retain -inf as the running
                    # maximum until a real key arrives (including negative logits).
                    running = high
                    if cutlass.const_expr(windowed or (self.cross and self.causal)):  # noqa: SIM102
                        if high == Float32(float("-inf")):
                            high = Float32(0.0)
                    if cutlass.const_expr(paired):
                        corr = _exp((maximum[i] - high) * 0.125)
                    else:
                        corr = _exp(maximum[i] - high)
                    maximum[i] = running if cutlass.const_expr(windowed) else high
                    if cutlass.const_expr(paired):
                        pair_sum = (Float32(0.0), Float32(0.0))
                        factor = Float32(0.125 * 1.4426950408889634)
                        for j in cutlass.range_constexpr(8):
                            center = cute.arch.add_packed_f32x2((scores[i, j, 0], scores[i, j, 1]), (-high, -high))
                            z = cute.arch.mul_packed_f32x2(center, (factor, factor))
                            a0, a1 = cute.math.exp2(z[0], fastmath=True), cute.math.exp2(z[1], fastmath=True)
                            pair_sum = cute.arch.add_packed_f32x2(pair_sum, (a0, a1))
                            scores[i, j, 0], scores[i, j, 1] = a0, a1
                        total = pair_sum[0] + pair_sum[1]
                    else:
                        total = Float32(0.0)
                        for j in cutlass.range_constexpr(8):
                            for l in cutlass.range_constexpr(2):
                                p = _exp(scores[i, j, l] - high)
                                total += p
                                scores[i, j, l] = p
                    denom[i] = denom[i] * corr + total
                    for j in cutlass.range_constexpr(d // 8):
                        if cutlass.const_expr(paired):
                            acc[i, j, 0], acc[i, j, 1] = cute.arch.mul_packed_f32x2(
                                (acc[i, j, 0], acc[i, j, 1]), (corr, corr)
                            )
                        else:
                            for l in cutlass.range_constexpr(2):
                                acc[i, j, l] *= corr
                p8 = _compress(scores, Float32(256.0), local)
                ps = cute.make_rmem_tensor((1, 2), Int32)
                ps.fill(119)
                if cutlass.const_expr(self.defer_value):
                    vals = _fragment(sm, base + 16 * d, 64, d, True)
                    cute.arch.sync_threads()
                _gemm(p8, vals, ps, sv, acc)
            cute.arch.cp_async_wait_group(0)
            for i in cutlass.range_constexpr(self.rows // 8):
                token = row + lane // 4 + i * 8
                total = _sum(denom[i], 4)
                r = Float32(1.0) / total
                if cutlass.const_expr(windowed):
                    if total == 0.0:
                        r = Float32(0.0)
                        maximum[i] = Float32(0.0)
                elif cutlass.const_expr(self.cross):  # noqa: SIM102
                    if end == first or (self.causal and token + shift < first):
                        r = Float32(0.0)
                if self.full or token < q_end:  # noqa: SIM102 - keep the full-tile specialization
                    if lane % 4 == 0:
                        if cutlass.const_expr(self.inference_scale is None):
                            args[8][h * t + token] = maximum[i]
                            args[9][h * t + token] = r
                        elif cutlass.const_expr(self.write_lse):
                            idx = h * t + token
                            if cutlass.const_expr(self.dense):
                                idx = (b * self.hq + h) * bound + token - b * bound
                            peak = maximum[i]
                            if cutlass.const_expr(paired):
                                peak *= 0.125
                            args[8][idx] = peak + cute.math.log(total)
                base = (token * self.hq + h) * d
                if cutlass.const_expr(self.packed_output):
                    # A four-lane subgroup holds 32 channels across four
                    # MMA fragments. Reduce their normalized FP32 peak
                    # before rounding once into feature-axis E4M3.
                    scales = args[10]
                    for group in cutlass.range_constexpr(d // 32):
                        peak = Int32(0)
                        for j in cutlass.range_constexpr(4):
                            col = group * 4 + j
                            for l in cutlass.range_constexpr(2):
                                value = acc[i, col, l] * r
                                acc[i, col, l] = value
                                peak = cutlass.max(peak, value.bitcast(Int32) & 0x7FFFFFFF)
                        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 1))
                        peak = cutlass.max(peak, cute.arch.shuffle_sync_bfly(peak, 2))
                        code, factor = _scale(peak)
                        if self.full or token < q_end:
                            if lane % 4 == 0:
                                scales[base // 32 + group] = Uint8(code)
                            for j in cutlass.range_constexpr(4):
                                col = group * 4 + j
                                pair = _encode(acc[i, col, 0] * factor, acc[i, col, 1] * factor)
                                idx = base + col * 8 + lane % 4 * 2
                                nvvm.inline_ptx_hl(
                                    "st.global.b16 [{$r0}], {$r1};", read_only_args=[out.iterator + idx, pair]
                                )
                elif self.full or token < q_end:
                    for j in cutlass.range_constexpr(d // 8):
                        idx = base + j * 8 + lane % 4 * 2
                        _store_pair(out, idx, acc[i, j, 0] * r, acc[i, j, 1] * r)


@cute.jit
def _stage_stats(sm, slot, maximum, inverse, delta, offset):
    # Eight lanes copy the three 32-token rows once for all eight warps.
    # The subsequent Q/dO commit and wait also cover these copies.
    tid = cute.arch.thread_idx()[0]
    if tid < 8:
        for i in cutlass.range_constexpr(3):
            src = (maximum, inverse, delta)[i].iterator + offset + tid * 4
            dst = sm.iterator + slot * 96 + i * 32 + tid * 4
            nvvm.inline_ptx_hl(
                "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;", read_only_args=[dst.toint(), src]
            )


@cute.jit
def _stage_ragged_stats(sm, slot, fields, start, end, zero_pad: cutlass.Constexpr):
    # A sequence can start at any FP32 element. The first warp issues
    # scalar asynchronous copies and clamps the last partial square.
    lane = cute.arch.thread_idx()[0]
    if lane < 32:
        for field in cutlass.range_constexpr(len(fields)):
            dst = sm.iterator + (slot * len(fields) + field) * 32 + lane
            src = fields[field].iterator + cutlass.min(start + lane, end - 1)
            if cutlass.const_expr(zero_pad):
                # Q and dO already zero-fill missing rows. Zero all three
                # statistics so exp(0 - 0) * reciprocal is exactly zero.
                nvvm.inline_ptx_hl(
                    "cp.async.ca.shared.global [{$r0}], [{$r1}], 4, {$r2};",
                    read_only_args=[dst.toint(), src, Int32(start + lane < end) * 4],
                )
            else:
                nvvm.inline_ptx_hl(
                    "cp.async.ca.shared.global [{$r0}], [{$r1}], 4;", read_only_args=[dst.toint(), src]
                )


@dataclass(frozen=True)
class Backward:
    hk: int
    d: int
    causal: bool
    mode: int
    warps: int = 2
    stages: int = 2
    compiler: int = 0
    full: bool = False
    raster: int = 0  # Tile first (0), costliest first (1), heads first (2), or grouped sequences (3, 4).
    vector_kv: bool = False
    group: int = 1
    reload_mask: int = 0  # K transpose, V, K in bits 0, 1 and 2.
    prefetch_stats: bool = False
    combined: bool = False
    cross: bool = False
    hq: int = 8
    stage_stats: bool = False
    ragged_stats: bool = False
    local_pairs: bool = False
    window: tuple[int, int] = (-1, -1)

    @cute.jit
    def __call__(self, x, args, t: Int32, bound: Int32, batch: Int32, stream):
        tiles = cute.ceil_div(bound, self.warps * 16)
        grid = (tiles, self.hq // self.group, batch)
        # Advance heads before moving to the next K tile. Concurrent CTAs
        # update independent dQ heads while reusing the sequence's Q/dO rows.
        if cutlass.const_expr(self.raster == 2):
            grid = (self.hq // self.group, tiles, batch)
        if cutlass.const_expr(self.raster == 1):
            grid = (self.hq // self.group, batch, tiles)
        if cutlass.const_expr(self.raster in (3, 4)):
            group = cutlass.const_expr(self.raster)
            grid = (group * (self.hq // self.group), tiles, cute.ceil_div(batch, group))
        self.kernel((x, *args), t, bound).launch(
            grid=grid,
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, args, t: Int32, bound: Int32):
        q, qs, k, ks, v, vs, cu, mx, inv, dy, dys, delta, dq, dk, dv = args[:15]
        block, h, b = cute.arch.block_idx()
        if cutlass.const_expr(self.raster == 2):
            h, block, b = cute.arch.block_idx()
        if cutlass.const_expr(self.raster == 1):
            h, b, panel = cute.arch.block_idx()
            block = panel
        if cutlass.const_expr(self.raster in (3, 4)):
            flat, panel, group_id = cute.arch.block_idx()
            h = flat % (self.hq // self.group)
            b = group_id * self.raster + flat // (self.hq // self.group)
            block = panel
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        n = cutlass.const_expr(self.warps * 16)
        width = cutlass.const_expr(self.d * 2 // self.warps)
        d = cutlass.const_expr(self.d)
        if cutlass.const_expr(self.full):
            first, end = b * bound, (b + 1) * bound
        else:
            first, end = cu[b], cu[b + 1]
        q_first, q_end = first, end
        if cutlass.const_expr(self.cross):
            memory = args[15]
            first, end = memory[b], memory[b + 1]
        shift = end - q_end
        start = first + block * n
        h0 = h * self.group
        kh = h0 // (self.hq // self.hk)
        size = cutlass.const_expr(max(n * d // 4, self.stages * 16 * d))
        # The K tile remains live throughout replay. Optionally retain V as
        # well and fetch fragments just before use to shorten live ranges.
        offset = cutlass.const_expr(n * d // 2 if self.reload_mask & 2 else n * d // 4)
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout((size + offset,)), byte_alignment=128
        )
        pipe = cute.make_tensor(sm.iterator + offset, cute.make_layout((size,)))
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout((n * 8,)), byte_alignment=128
        )
        peaks = cutlass.memory.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout((self.warps + self.warps // 2,))
        )
        local = cutlass.const_expr(self.ragged_stats and self.local_pairs)
        staged = cutlass.const_expr(self.stage_stats or self.ragged_stats)
        if cutlass.const_expr(staged):
            stats_s = cutlass.memory.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout((self.stages * 96,)), byte_alignment=128
            )
        if start < end:
            _stage_pair(k, v, sm, 0, start, end, kh, self.hk, n, d, self.warps, self.full)
            row = start + warp * 16
            sk = _codes(ks, row, end, kh, self.hk, 16, d)
            sv = _codes(vs, row, end, kh, self.hk, 16, d)
            gk = cute.make_rmem_tensor((2,), Float32)
            gk.fill(1.0)
            for i in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.mode > 0):
                    gk[i] = Float32(args[15][cutlass.min(row + lane // 4 + i * 8, end - 1) * self.hk + kh])
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            if cutlass.const_expr(not (self.reload_mask & 4)):
                keys_cache = _fragment(sm, warp * 4 * d, 16, d, False)
            feature = warp // 2 * width
            if cutlass.const_expr(not (self.reload_mask & 1)):
                kt_cache = _fragment(sm, 0, n, width, True, feature // 16, d)
            st = cute.make_rmem_tensor(((width + 31) // 32, n // 32), Int32)
            for j in cutlass.range_constexpr((width + 31) // 32):
                for i in cutlass.range_constexpr(n // 32):
                    st[j, i] = Int32(
                        ks[
                            (cutlass.min(start + i * 32, end - 1) * self.hk + kh) * (d // 32)
                            + feature // 32
                            + j
                        ]
                    )
            if cutlass.const_expr(not (self.reload_mask & 2)):
                vals_cache = _fragment(pipe, warp * 4 * d, 16, d, False)
            cute.arch.sync_threads()
            lo = q_first
            windowed = cutlass.const_expr(self.window != (-1, -1))
            if cutlass.const_expr(windowed):
                # Reverse [i+shift-L, i+shift+R] for a CTA owning n keys.
                # Round outward to sequence-local 32-token Q/dO scale squares.
                if cutlass.const_expr(self.window[1] >= 0):
                    skip = cutlass.max(0, start - shift - self.window[1] - q_first)
                    lo = cutlass.min(q_end, q_first + (skip // 32) * 32)
                if cutlass.const_expr(self.window[0] >= 0):
                    span = cutlass.max(0, start + n - shift + self.window[0] - lo)
                    q_end = cutlass.min(q_end, lo + cute.ceil_div(span, 32) * 32)
            elif cutlass.const_expr(self.causal):
                lo = start
                if cutlass.const_expr(self.cross):
                    # Keep dS scale groups aligned to the query sequence origin.
                    skip = cutlass.max(0, start - shift - q_first)
                    lo = cutlass.min(q_end, q_first + (skip // 32) * 32)
            if cutlass.const_expr(staged):
                # Each lane owns one Q/dO code packet. The fixed 512 path
                # duplicates the packets across the two half-warps.
                if cutlass.const_expr(self.ragged_stats):
                    source = cutlass.min(lo + lane * 32, q_end - 1)
                else:
                    source = lo + (lane % 16) * 32
                scale_idx = (source * self.hq + h0) * 2
                all_codes = (
                    Int32(qs[scale_idx])
                    | (Int32(qs[scale_idx + 1]) << 8)
                    | (Int32(dys[scale_idx]) << 16)
                    | (Int32(dys[scale_idx + 1]) << 24)
                )
            for z in cutlass.range_constexpr(self.stages - 1):
                if cutlass.const_expr(self.stage_stats):
                    _stage_stats(stats_s, z, mx, inv, delta, h0 * t + lo + z * 32)
                elif cutlass.const_expr(self.ragged_stats):
                    _stage_ragged_stats(stats_s, z, (mx, inv, delta), h0 * t + lo, h0 * t + q_end, local)
                _stage_pair(
                    q,
                    dy,
                    pipe,
                    z,
                    lo + (z // self.group) * 32,
                    q_end,
                    h0 + z % self.group,
                    self.hq,
                    32,
                    d,
                    self.warps,
                    self.full,
                )
            grad_k = cute.make_rmem_tensor((2, d // 8, 2), Float32)
            grad_v = cute.make_rmem_tensor((2, d // 8, 2), Float32)
            grad_k.fill(0.0)
            grad_v.fill(0.0)
            # Consecutive query heads share one KV tile. When the entire
            # group is local the FP32 dK/dV accumulators are final, so only
            # dQ needs a global reduction. Keep every head's dS square separate.
            tiles = cute.ceil_div(q_end - lo, 32) * self.group
            if cutlass.const_expr(self.stage_stats):
                tiles = cutlass.const_expr(16)
            for tile in cutlass.range(tiles, unroll=1):
                query_head = h0 + tile % self.group
                col = lo + (tile // self.group) * 32
                new = tile + self.stages - 1
                if cutlass.const_expr(self.stage_stats):
                    if new < 16:
                        _stage_stats(stats_s, new % self.stages, mx, inv, delta, h0 * t + lo + new * 32)
                elif cutlass.const_expr(self.ragged_stats):  # noqa: SIM102
                    if new < tiles:
                        _stage_ragged_stats(
                            stats_s, new % self.stages, (mx, inv, delta), h0 * t + lo + new * 32, h0 * t + q_end, local
                        )
                _stage_pair(
                    q,
                    dy,
                    pipe,
                    new % self.stages,
                    lo + (new // self.group) * 32,
                    q_end,
                    h0 + new % self.group,
                    self.hq,
                    32,
                    d,
                    self.warps,
                    self.full,
                )
                if cutlass.const_expr(staged):
                    codes = cute.arch.shuffle_sync(all_codes, tile)
                    sq = cute.make_rmem_tensor((1, 2), Int32)
                    sy = cute.make_rmem_tensor((1, 2), Int32)
                    sq[0, 0] = codes & 255
                    sq[0, 1] = (codes >> 8) & 255
                    sy[0, 0] = (codes >> 16) & 255
                    sy[0, 1] = (codes >> 24) & 255
                else:
                    sq = _codes(qs, col, q_end, query_head, self.hq, 32, d)
                    sy = _codes(dys, col, q_end, query_head, self.hq, 32, d)
                # Fetch softmax state while the next Q/dO panel is in flight.
                # On ragged panels each lane owns a single clamped token.
                if cutlass.const_expr(self.prefetch_stats and not self.full):
                    where = query_head * t + cutlass.min(col + lane, q_end - 1)
                    row_max, row_inv, row_delta = mx[where], inv[where], delta[where]
                if cutlass.const_expr(self.prefetch_stats and self.full and not staged):
                    stats = cute.make_rmem_tensor((4, 2, 3), Float32)
                    for part in cutlass.range_constexpr(4):
                        where = query_head * t + col + part * 8 + lane % 4 * 2
                        for field in cutlass.range_constexpr(3):
                            left, right = nvvm.inline_ptx_hl(
                                "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
                                write_only_types=[Float32, Float32],
                                read_only_args=[(mx, inv, delta)[field].iterator + where],
                            )
                            stats[part, 0, field] = left
                            stats[part, 1, field] = right
                base = (tile % self.stages) * 16 * d
                cute.arch.cp_async_wait_group(self.stages - 1)
                cute.arch.sync_threads()
                if cutlass.const_expr(self.reload_mask & 4):
                    keys = _fragment(sm, warp * 4 * d, 16, d, False)
                else:
                    keys = keys_cache
                query = _fragment(pipe, base, 32, d, False)
                scores = cute.make_rmem_tensor((2, 4, 2), Float32)
                scores.fill(0.0)
                _gemm(keys, query, sk, sq, scores)
                if cutlass.const_expr(self.reload_mask & 2):
                    vals = _fragment(sm, n * d // 4 + warp * 4 * d, 16, d, False)
                else:
                    vals = vals_cache
                dout = _fragment(pipe, base + 8 * d, 32, d, False)
                ds = cute.make_rmem_tensor((2, 4, 2), Float32)
                ds.fill(0.0)
                _gemm(vals, dout, sv, sy, ds)
                if cutlass.const_expr(windowed):
                    _window_mask(scores, row - shift, col, 16, 32, self.window[1], self.window[0])
                if cutlass.const_expr(staged):
                    # Shorten the serial max chain without changing the dS scale.
                    local_peak = cute.make_rmem_tensor((4,), Int32)
                    local_peak.fill(0)
                peak = Int32(0)
                for j in cutlass.range_constexpr(4):
                    for l in cutlass.range_constexpr(2):
                        token = col + j * 8 + lane % 4 * 2 + l
                        safe = token if cutlass.const_expr(self.full) else cutlass.min(token, q_end - 1)
                        if cutlass.const_expr(self.prefetch_stats and not self.full):
                            owner = j * 8 + lane % 4 * 2 + l
                            maximum = cute.arch.shuffle_sync(row_max, owner)
                            reciprocal = cute.arch.shuffle_sync(row_inv, owner)
                            correction = cute.arch.shuffle_sync(row_delta, owner)
                        elif cutlass.const_expr(staged):
                            off = (tile % self.stages) * 96 + j * 8 + lane % 4 * 2 + l
                            maximum, reciprocal, correction = stats_s[off], stats_s[off + 32], stats_s[off + 64]
                        elif cutlass.const_expr(self.prefetch_stats):
                            maximum, reciprocal, correction = stats[j, l, 0], stats[j, l, 1], stats[j, l, 2]
                        else:
                            stat = query_head * t + safe
                            maximum, reciprocal, correction = mx[stat], inv[stat], delta[stat]
                        gq = Float32(1.0)
                        if cutlass.const_expr(self.mode == 2):
                            gq = Float32(args[16][safe * self.hq + query_head])
                        for i in cutlass.range_constexpr(2):
                            key = row + i * 8 + lane // 4
                            if cutlass.const_expr(d == 64):
                                s = scores[i, j, l] * (gk[i] * (d**-0.5)) * gq
                            else:
                                s = scores[i, j, l] * (d**-0.5) * gk[i] * gq
                            p = _exp(s - maximum) * reciprocal
                            if cutlass.const_expr(local):
                                if not self.full and key >= end:
                                    p = Float32(0.0)
                            elif not self.full and (key >= end or token >= q_end):
                                p = Float32(0.0)
                            if cutlass.const_expr(self.causal and not windowed):  # noqa: SIM102
                                if key > token + shift:
                                    p = Float32(0.0)
                            scores[i, j, l] = p
                            diff = p * (ds[i, j, l] - correction) * gk[i] * gq
                            ds[i, j, l] = diff
                            magnitude = diff.bitcast(Int32) & 0x7FFFFFFF
                            if cutlass.const_expr(staged):
                                local_peak[j] = cutlass.max(local_peak[j], magnitude)
                            else:
                                peak = cutlass.max(peak, magnitude)
                if cutlass.const_expr(staged):
                    peak = cutlass.max(
                        cutlass.max(local_peak[0], local_peak[1]), cutlass.max(local_peak[2], local_peak[3])
                    )
                peak = _warp_max(peak)
                if lane == 0:
                    peaks[warp] = peak
                p8 = _compress(scores, Float32(256.0), local)
                ps = cute.make_rmem_tensor((1, 1), Int32)
                ps.fill(119)
                dt = _fragment(pipe, base + 8 * d, 32, d, True, local_pairs=local)
                _gemm(p8, dt, ps, _transpose(sy), grad_v)
                cute.arch.sync_threads()
                shared_peak = cutlass.max(peak, peaks[warp ^ 1])
                code, recip = _scale(shared_peak)
                if lane == 0 and warp % 2 == 0:
                    peaks[self.warps + warp // 2] = code
                ds8 = _compress(ds, recip, local)
                for i in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(2):
                        scratch[_address(warp * 16 + i * 8 + lane // 4, j, 32) + lane % 4] = ds8[i, j]
                sds = cute.make_rmem_tensor((1, 1), Int32)
                sds[0, 0] = code
                qt = _fragment(pipe, base, 32, d, True, local_pairs=local)
                if cutlass.const_expr(not staged):
                    cute.arch.sync_threads()
                _gemm(ds8, qt, sds, _transpose(sq), grad_k)
                if cutlass.const_expr(staged):
                    # dK uses only warp-local fragments. Wait for peer
                    # writes to scratch just before dQ reads them.
                    cute.arch.sync_threads()
                # The CTA exchanges dS squares. Each warp now owns a 16 by
                # width output slice and combines both K tiles before the atomic.
                dst = _fragment(scratch, 0, n, 16, True, warp % 2, 32)
                sdqt = cute.make_rmem_tensor((1, n // 32), Int32)
                for i in cutlass.range_constexpr(n // 32):
                    sdqt[0, i] = peaks[self.warps + i]
                grad_q = cute.make_rmem_tensor((2, width // 8, 2), Float32)
                grad_q.fill(0.0)
                if cutlass.const_expr(self.reload_mask & 1):
                    kt = _fragment(sm, 0, n, width, True, feature // 16, d)
                else:
                    kt = kt_cache
                _gemm(dst, kt, sdqt, st, grad_q)
                for i in cutlass.range_constexpr(2):
                    # dS still has paired rows after the shared transpose.
                    qrow = i * 8 + lane // 4
                    if cutlass.const_expr(local):
                        qrow = _paired_row(qrow)
                    token = col + warp % 2 * 16 + qrow
                    if self.full or token < q_end:
                        for j in cutlass.range_constexpr(width // 8):
                            idx = (token * self.hq + query_head) * d + feature + j * 8 + lane % 4 * 2
                            nvvm.inline_ptx_hl(
                                "red.relaxed.gpu.global.add.v2.f32 [{$r0}], { {$r1}, {$r2} };",
                                read_only_args=[
                                    dq.iterator + idx,
                                    grad_q[i, j, 0] * (d**-0.5),
                                    grad_q[i, j, 1] * (d**-0.5),
                                ],
                            )
            cute.arch.cp_async_wait_group(0)
            for i in cutlass.range_constexpr(2):
                key = row + i * 8 + lane // 4
                if self.full or key < end:
                    for j in cutlass.range_constexpr(d // 8):
                        idx = (key * self.hk + kh) * d + j * 8 + lane % 4 * 2
                        if cutlass.const_expr(self.hk * self.group == self.hq):
                            if cutlass.const_expr(self.combined):
                                prefix = cutlass.const_expr(self.hq * (1 - int(self.cross)))
                                idx = (key * (prefix + 2 * self.hk) + prefix + kh) * d + j * 8 + lane % 4 * 2
                            _store_pair(dk, idx, grad_k[i, j, 0] * (d**-0.5), grad_k[i, j, 1] * (d**-0.5))
                            if cutlass.const_expr(self.combined):
                                idx += self.hk * d
                            _store_pair(dv, idx, grad_v[i, j, 0], grad_v[i, j, 1])
                        elif cutlass.const_expr(self.vector_kv):
                            nvvm.inline_ptx_hl(
                                "red.relaxed.gpu.global.add.v2.f32 [{$r0}], { {$r1}, {$r2} };",
                                read_only_args=[
                                    dk.iterator + idx,
                                    grad_k[i, j, 0] * (d**-0.5),
                                    grad_k[i, j, 1] * (d**-0.5),
                                ],
                            )
                            nvvm.inline_ptx_hl(
                                "red.relaxed.gpu.global.add.v2.f32 [{$r0}], { {$r1}, {$r2} };",
                                read_only_args=[dv.iterator + idx, grad_v[i, j, 0], grad_v[i, j, 1]],
                            )
                        else:
                            for l in cutlass.range_constexpr(2):
                                cute.arch.atomic_add(dk.iterator + idx + l, grad_k[i, j, l] * (d**-0.5))
                                cute.arch.atomic_add(dv.iterator + idx + l, grad_v[i, j, l])


@dataclass(frozen=True)
class Inverse:
    """Reconstruct normalized inputs from the saved MX payload. Ignore score fits."""

    hk: int
    d: int
    rows: int = 8
    compiler: int = 0
    interleave: bool = False
    unroll: int = 2
    combined: bool = False
    hq: int = 8
    cross: bool = False

    @cute.jit
    def __call__(self, x, args, t: Int32, bound: Int32, batch: Int32, stream):
        if cutlass.const_expr(self.cross):
            # The second extent is Tk. Consecutive CTAs cover actual row
            # tiles, so the shorter side does not launch any padding CTAs.
            query_blocks = cute.ceil_div(t, self.rows * 4) * self.hq
            blocks = query_blocks + cute.ceil_div(bound, self.rows * 4) * self.hk
            self.independent((x, *args), t, bound, query_blocks).launch(
                grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream
            )
        else:
            heads = cutlass.const_expr(self.hq + self.hk)
            grid = (cute.ceil_div(t, self.rows * 4), heads, 1)
            if cutlass.const_expr(self.interleave):
                grid = (heads, cute.ceil_div(t, self.rows * 4), 1)
            self.kernel((x, *args), t).launch(grid=grid, block=(128, 1, 1), stream=stream)

    @cute.kernel
    def independent(self, args, t: Int32, tk: Int32, query_blocks: Int32):
        block, _, _ = cute.arch.block_idx()
        if block < query_blocks:
            h = block % self.hq
            tile = (block // self.hq) * 4 + cute.arch.warp_idx()
            if tile * self.rows < t:
                self.branch(args[0], args[6], args[7], args[8], args[12], args, h, h, tile, t, self.hq, True)
        else:
            h = (block - query_blocks) % self.hk
            tile = ((block - query_blocks) // self.hk) * 4 + cute.arch.warp_idx()
            if tile * self.rows < tk:
                self.branch(
                    args[1], args[9], args[10], args[11], args[13], args, h, h, tile, tk, self.hk, False
                )

    @cute.kernel
    def kernel(self, args, t: Int32):
        block, h, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.interleave):
            block, h = h, block
        tile = block * 4 + cute.arch.warp_idx()
        if tile * self.rows < t:
            if h < self.hq:
                self.branch(args[0], args[6], args[7], args[8], args[12], args, h, h, tile, t, self.hq, True)
            else:
                self.branch(
                    args[1],
                    args[9],
                    args[10],
                    args[11],
                    args[13],
                    args,
                    h - self.hq,
                    h,
                    tile,
                    t,
                    self.hk,
                    False,
                )

    @cute.jit
    def branch(
        self,
        dy,
        data,
        codes,
        rstd,
        dx,
        args,
        head,
        h,
        tile,
        t,
        heads: cutlass.Constexpr,
        query: cutlass.Constexpr,
    ):
        w, gain, sin, cos = args[2:6]
        partial = args[14]
        if cutlass.const_expr(self.cross and not query):
            sin, cos, partial = args[15:18]
        lane = cute.arch.lane_idx()
        d = cutlass.const_expr(self.d)
        half = cutlass.const_expr(d // 2)
        weights = cute.make_rmem_tensor((d // 32,), Float32)
        parts = cute.make_rmem_tensor((d // 32,), Float32)
        parts.fill(0.0)
        for j in cutlass.range_constexpr(d // 32):
            if cutlass.const_expr(query):
                weights[j] = w[j * 32 + lane] * _exp(gain[head])
            else:
                weights[j] = w[d + j * 32 + lane]
            if weights[j] == 0.0:
                nvvm.inline_ptx_hl("trap;")
        for i in cutlass.range(self.rows, unroll=self.unroll):
            token = tile * self.rows + i
            if token < t:
                row = token * heads + head
                dest = row
                if cutlass.const_expr(self.combined and not (self.cross and query)):
                    prefix = cutlass.const_expr(self.hq * (1 - int(self.cross)))
                    dest = token * (prefix + 2 * self.hk) + h
                dot = Float32(0.0)
                norm = cute.make_rmem_tensor((d // 32,), Float32)
                grad = cute.make_rmem_tensor((d // 32,), Float32)
                for j in cutlass.range_constexpr(half // 32):
                    other = cutlass.const_expr(j + half // 32)
                    pos = token * half + j * 32 + lane
                    sn, cs = sin[pos], cos[pos]
                    det = cs * cs + sn * sn
                    if not (det > 0.0):
                        nvvm.inline_ptx_hl("trap;")
                    idx = row * d + j * 32 + lane
                    src = idx
                    if cutlass.const_expr(self.combined and not query):
                        # K already occupies its final row. This warp owns both halves.
                        src = dest * d + j * 32 + lane
                    u = Float32(BFloat16(dy[src]))
                    v = Float32(BFloat16(dy[src + half]))
                    a = u * cs + v * sn
                    z = v * cs - u * sn
                    sc = row * (d // 32) + j
                    low = Float32(data[idx].bitcast(cutlass.Float8E4M3FN)) * (Int32(codes[sc]) << 23).bitcast(
                        Float32
                    )
                    high = Float32(data[idx + half].bitcast(cutlass.Float8E4M3FN)) * (
                        Int32(codes[sc + half // 32]) << 23
                    ).bitcast(Float32)
                    norm[j] = (low * cs + high * sn) / det / weights[j]
                    norm[other] = (high * cs - low * sn) / det / weights[other]
                    grad[j] = a * weights[j]
                    grad[other] = z * weights[other]
                    parts[j] += a * norm[j]
                    parts[other] += z * norm[other]
                    dot += u * low + v * high
                mean = _sum(dot, 32) * (1.0 / d)
                for j in cutlass.range_constexpr(d // 32):
                    dx[dest * d + j * 32 + lane] = BFloat16((grad[j] - norm[j] * mean) * rstd[row])
        stride = cutlass.const_expr((self.hq + self.hk, heads)[int(self.cross)])
        for j in cutlass.range_constexpr(d // 32):
            partial[(tile * stride + h) * d + j * 32 + lane] = parts[j]


@dataclass(frozen=True)
class Finish:
    hk: int
    d: int
    compiler: int = 0
    hq: int = 8

    @cute.jit
    def __call__(self, x, args, t: Int32, bound: Int32, batch: Int32, stream):
        self.kernel(x, args).launch(grid=(1, 1, 1), block=(self.hq * 32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x, args):
        w, gain, dw, dg = args
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        d = cutlass.const_expr(self.d)
        total = Float32(0.0)
        for j in cutlass.range_constexpr(d // 32):
            col = lane + j * 32
            total += x[warp * d + col] * (w[col] * _exp(gain[warp]))
        total = _sum(total, 32)
        if lane == 0:
            dg[warp] = total
        idx = cute.arch.thread_idx()[0]
        if idx < d:
            u, v = Float32(0.0), Float32(0.0)
            for h in cutlass.range_constexpr(self.hq):
                u += x[h * d + idx] * _exp(gain[h])
            for h in cutlass.range_constexpr(self.hk):
                v += x[(self.hq + h) * d + idx]
            dw[idx] = u
            dw[d + idx] = v
