"""Research kernels for the dense SiTU adjoint. Full 128-wide groups only."""

from dataclasses import dataclass
from functools import lru_cache

import cutlass
from cutlass import BFloat16, Float4E2M1FN, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from ..configs.nvfp4 import NVFP4Problem
from ..configs.pingpong import pingpong_config
from .nvfp4_gemm import _fake_nvfp4_scales
from .nvfp4_mlp import NVFP4SiTUKernel
from .pingpong import PingPongGemm
from .situ_eden import Codec, Fused, divide25, sigmoid_reciprocal, vector_load_ptx


@cute.jit
def offset(row, col, h):
    return row // 8 * h * 8 + col // 8 * 64 + row % 8 * 8 + col % 8


class Hidden(PingPongGemm):
    # Use the direct epilogue hook. dHidden follows the saved pairs' 8x8 layout.
    glu = True
    order_depth = 1

    def _setup_groups(self):
        pass

    @cute.jit
    def store_glu(self, acc, coords, out, factors, tile, group, partials):
        scale = factors[0] * factors[1]
        for j in cutlass.range_constexpr(cute.size(acc) // 2):
            row, col = (
                tile[2] * self.m + tile[0] * 128 + coords[2 * j][0],
                tile[1] * 128 + coords[2 * j][1],
            )
            nvvm.inline_ptx_hl(
                "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[
                    out.iterator + offset(row, col, self.n),
                    acc[2 * j] * scale,
                    acc[2 * j + 1] * scale,
                ],
            )


@lru_cache(maxsize=32)
def compile_small_dw(m, n, k, tile):
    """Smaller output tiles for underfilled dW grids, native scales throughout."""
    cfg = pingpong_config(fp4=True, tile_k=128)
    kernel = PingPongGemm(
        NVFP4Problem(m, n, k), cfg, outer_factor_mode="pair", dw_tile=tile
    )

    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    from ._expert_cache import compile_static

    return compile_static(
        ("situ_small_dw", m, n, k, tile),
        kernel,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, n, k),
        _fake_nvfp4_scales(m, k, cfg),
        _fake_nvfp4_scales(n, k, cfg),
        matrix(BFloat16, m, n),
        cute.runtime.make_fake_tensor(Float32, (2,), stride=(1,), assumed_align=4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


@lru_cache(maxsize=16)
def compile_hidden(m, h, k, alternating=False, experts=1):
    cfg = pingpong_config(
        fp4=True, tile_k=256 if not alternating and k % 256 == 0 else 128
    )

    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def vector(t, n):
        return cute.runtime.make_fake_tensor(t, (n,), stride=(1,), assumed_align=4)

    cls = Alternating if alternating else Hidden
    kernel = cls(NVFP4Problem(m, h, k), cfg, outer_factor_mode="pair", experts=experts)
    m *= experts
    out = matrix(Float32, m, h)
    args = vector(Float32, 2)
    if alternating:
        kernel.ab_stage = 1
        out = matrix(cutlass.Uint8, m, h)
        args = (
            args,
            vector(Float32, m),
            matrix(BFloat16, m, 2 * h),
            vector(Float32, 128),
            vector(Float32, 128),
            vector(BFloat16, m * h // 8),
            vector(cutlass.Uint8, m * h),
            vector(BFloat16, m * h // 8),
        )
    from ._expert_cache import compile_static

    return compile_static(
        ("situ_hidden", m, h, k, alternating, experts),
        kernel,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, experts * h, k),
        _fake_nvfp4_scales(m, k, cfg),
        _fake_nvfp4_scales(experts * h, k, cfg),
        out,
        args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


@dataclass(frozen=True)
class Derivative(Codec):
    direction: str
    width: int
    threads: int = 128
    vpl: int = 4
    capacity: int = 0
    route_dot: bool = False
    refine: bool = False
    rotation_size: int = 128
    reuse_gate: bool = False
    wide_loads: bool = False
    stream_reads: bool = False
    rotate_dw: bool = True
    ptx_pairs = False
    unroll_dw = True
    collect_peaks = False
    lookup = False
    emit = Fused.emit
    wide_exchange = False
    xor_exchange = True
    beta = 4.0
    linear_beta = 25.0
    _values = NVFP4SiTUKernel._values
    _tanh = NVFP4SiTUKernel._tanh
    exchange_column = Fused.exchange_column

    def __post_init__(self):
        if self.direction == "paired" and (
            self.width not in (16, 32)
            or self.threads != self.width * 8
            or self.vpl != 16
            or not self.refine
        ):
            raise ValueError("Paired SiTU requires eight 16-value lanes per row")

    @property
    def vector_signs(self):
        return self.wide_loads

    @cute.jit
    def __call__(self, dz, args, m: Int32, h: Int32, stream):
        self.kernel(dz, args, m, h).launch(
            grid=(m * h // (128 * self.width), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def pair(self, dz, pre, equalizer, row, col, h):
        at = offset(row, col, h)
        word = nvvm.inline_ptx_hl(
            "ld.global.b32 {$w0}, [{$r0}];",
            write_only_types=[Uint32],
            read_only_args=[pre.iterator + at * 2],
        )
        g = Uint16(word).bitcast(BFloat16).to(Float32)
        u = Uint16(word >> 16).bitcast(BFloat16).to(Float32)
        _, dg, du = self._values(g, u)
        return (dz[at] * dg) * equalizer[row], (dz[at] * du) * equalizer[row]

    @cute.kernel
    def kernel(self, dz, args, m: Int32, h: Int32):
        eq, pre, sx, sw, qx, tx, qw, tw = args[:8]
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        warps = self.threads // 32
        width = self.width
        lane = tid % 32
        if cutlass.const_expr(self.direction in ("x", "paired") and self.refine):
            # Aligned FP32 dHidden values and packed BF16 gate/up
            # pairs share an offset in the saved 8x8 layout.
            if cutlass.const_expr(self.direction == "paired"):
                # Each eight lanes load a row. One lane per 16 rows then
                # consumes a complete column of the transposed RHT16 group.
                rows = self.width
                lanes = rows // 16
                base_row = block // (h // 128) * rows
                base_col = block % (h // 128) * 128
                row = base_row + tid // 8
                col = base_col + tid % 8 * 16
                start = row * h + col
            else:
                start = tid * self.vpl + block * 128 * width
                row, col = start // h, start % h
            a = cute.make_rmem_tensor(self.vpl, Float32)
            b = cute.make_rmem_tensor(self.vpl, Float32)
            vals = cute.make_rmem_tensor(16, Float32)
            load_width = 8 if cutlass.const_expr(self.wide_loads) else 4
            eqval = eq[row]
            for chunk in cutlass.range_constexpr(self.vpl // load_width):
                at = offset(row, col + chunk * load_width, h)
                # Both copied fragments feed dX, dW and the route reduction
                # here. Only the paired schedule may evict them on this load.
                v = nvvm.inline_ptx_hl(
                    vector_load_ptx(load_width, "f32", self.stream_reads),
                    write_only_types=[Float32] * load_width,
                    read_only_args=[dz.iterator + at],
                )
                words = nvvm.inline_ptx_hl(
                    vector_load_ptx(load_width, "b32", self.stream_reads),
                    write_only_types=[Uint32] * load_width,
                    read_only_args=[pre.iterator + at * 2],
                )
                for j in cutlass.range_constexpr(load_width):
                    if cutlass.const_expr(self.lookup):
                        dg, du = self.lookup_pair(words[j], args[-1])
                    else:
                        g = Uint16(words[j]).bitcast(BFloat16).to(Float32)
                        u = Uint16(words[j] >> 16).bitcast(BFloat16).to(Float32)
                        _, dg, du = self._values(g, u)
                    a[load_width * chunk + j] = (v[j] * dg) * eqval
                    b[load_width * chunk + j] = (v[j] * du) * eqval
                    vals[load_width * chunk + j] = v[j]
            if cutlass.const_expr(self.route_dot):
                self.route_dot16(args[9], args[10], vals, start, h, args[8])
            if cutlass.const_expr(self.direction == "paired"):
                # Keep both FP32 derivatives before the row transform mutates them.
                scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                    Float32,
                    cute.make_layout((2, rows, 128), stride=(rows * 128, 128, 1)),
                )
                lr = tid // 8
                # Only the dW copy is signed here. The dX operand uses
                # independent signs or an unrotated square weight.
                sign = Float32(1)
                if cutlass.const_expr(self.rotate_dw):  # noqa: SIM102
                    if sw[row % 128] < Float32(0.5):
                        sign = Float32(-1)
                for j in cutlass.range_constexpr(16):
                    sc = (j * 8 + tid % 8) ^ ((lr % 4) * 8)
                    if cutlass.const_expr(self.wide_loads):
                        # Split the banks read by the two lanes per column.
                        sc = sc ^ ((lr // 16) * 16)
                    scratch[0, lr, sc] = a[j] * sign
                    scratch[1, lr, sc] = b[j] * sign
            px0 = self.emit(a, sx, qx, tx, row * 2 * h + col, not self.reuse_gate)
            px1 = self.emit(b, sx, qx, tx, row * 2 * h + h + col, not self.reuse_gate)
            if cutlass.const_expr(self.direction == "paired"):
                cute.arch.sync_threads()
                # Undo the bank permutation and rotate along expert slots.
                # Capacity is padded to 128, so the tile cannot span experts.
                local = base_row + tid % lanes * 16
                axis = tid // lanes
                column = base_col + (axis % 8) * 16 + axis // 8
                expert = local // self.capacity
                dest = (expert * 2 * h + column) * self.capacity + local % self.capacity
                unroll = (
                    2 if cutlass.const_expr(self.wide_loads and self.unroll_dw) else 1
                )
                pw = Int32(0)
                for half in cutlass.range(0, 2, unroll=unroll):
                    t = cute.make_rmem_tensor(16, Float32)
                    for j in cutlass.range_constexpr(16):
                        sc = axis ^ ((j % 4) * 8)
                        if cutlass.const_expr(self.wide_loads):
                            sc = sc ^ ((tid % lanes) * 16)
                        t[j] = scratch[half, tid % lanes * 16 + j, sc]
                    value = self.wide_eden(
                        t,
                        sw,
                        qw,
                        tw,
                        dest + half * h * self.capacity,
                        rotate=self.rotate_dw,
                        presigned=True,
                    )
                    if cutlass.const_expr(self.collect_peaks):
                        pw = cutlass.max(pw, value)
                if cutlass.const_expr(self.collect_peaks):
                    # The codec returns the bits of each rounded BF16 scale.
                    # Both gate and up contribute to each orientation.
                    self.publish(args[-2], m, h, cutlass.max(px0, px1), pw)
        elif cutlass.const_expr(self.direction == "x"):
            for i in cutlass.range(
                0, width * 128 // (self.threads * self.vpl), unroll=1
            ):
                start = block * width * 128 + (i * self.threads + tid) * self.vpl
                row, col = start // h, start % h
                a = cute.make_rmem_tensor(self.vpl, Float32)
                b = cute.make_rmem_tensor(self.vpl, Float32)
                for j in cutlass.range_constexpr(self.vpl):
                    a[j], b[j] = self.pair(dz, pre, eq, row, col + j, h)
                if cutlass.const_expr(self.route_dot):
                    vals = cute.make_rmem_tensor(4, Float32)
                    for j in cutlass.range_constexpr(4):
                        vals[j] = dz[offset(row, col + j, h)]
                    self.route_dot4(args[9], args[10], vals, start, h, args[8])
                self.emit(a, sx, qx, tx, row * 2 * h + col, not self.reuse_gate)
                self.emit(b, sx, qx, tx, row * 2 * h + h + col, not self.reuse_gate)
        else:
            row0 = block // (h // width) * 128
            col0 = block % (h // width) * width
            stride, origin = m, row0
            if cutlass.const_expr(self.capacity > 0):
                stride = Int32(self.capacity)
                origin = (
                    row0 // self.capacity * self.capacity * (2 * h)
                    + row0 % self.capacity
                )
            if cutlass.const_expr(self.direction == "dual"):
                scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                    Float32, cute.make_layout((128, 128), stride=(128, 1))
                )
                up = cute.make_rmem_tensor(16384 // self.threads, Float32)
                for half in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(16384 // self.threads):
                        idx = i * self.threads + tid
                        r, c = idx // 128, idx % 128
                        if cutlass.const_expr(half == 0):
                            val, up[i] = self.pair(dz, pre, eq, row0 + r, col0 + c, h)
                        else:
                            val = up[i]
                        scratch[r, self.exchange_column(r, c)] = val
                    cute.arch.sync_threads()
                    for i in cutlass.range(0, 128 // warps, unroll=1):
                        r, c = i * warps + tid // 32, lane * 4
                        a = cute.make_rmem_tensor(4, Float32)
                        b = cute.make_rmem_tensor(4, Float32)
                        for j in cutlass.range_constexpr(4):
                            a[j] = scratch[r, self.exchange_column(r, c + j)]
                            b[j] = scratch[c + j, self.exchange_column(c + j, r)]
                        self.eden(
                            a, sx, qx, tx, (row0 + r) * 2 * h + half * h + col0 + c
                        )
                        self.eden(
                            b, sw, qw, tw, (half * h + col0 + r) * stride + origin + c
                        )
                    cute.arch.sync_threads()
            else:
                scratch = cutlass.memory.SmemAllocator().allocate_tensor(
                    Float32,
                    cute.make_layout(
                        (2, 128, width), stride=(128 * (width + 1), width + 1, 1)
                    ),
                )
                for i in cutlass.range(0, 128 * width // self.threads, unroll=4):
                    idx = i * self.threads + tid
                    r, c = idx // width, idx % width
                    # The 8-wide strip reads consecutive saved words.
                    # Transpose the lane groups along the shared row axis.
                    sr = r // self.vpl + (128 // self.vpl) * (r % self.vpl)
                    scratch[0, sr, c], scratch[1, sr, c] = self.pair(
                        dz, pre, eq, row0 + r, col0 + c, h
                    )
                cute.arch.sync_threads()
                for i in cutlass.range(
                    0, width * 128 // (self.threads * self.vpl), unroll=1
                ):
                    idx = (i * self.threads + tid) * self.vpl
                    c, r = idx // 128, idx % 128
                    for half in cutlass.range_constexpr(2):
                        a = cute.make_rmem_tensor(self.vpl, Float32)
                        for j in cutlass.range_constexpr(self.vpl):
                            a[j] = scratch[
                                half, r // self.vpl + (128 // self.vpl) * j, c
                            ]
                        self.emit(
                            a, sw, qw, tw, (half * h + col0 + c) * stride + origin + r
                        )


class CorrectedDerivative(Derivative):
    """Paired SiTU using the same corrected divisions as FmaGate."""

    zero_safe = True

    @cute.jit
    def _values(self, gate, up):
        t = self._tanh(gate * Float32(0.25))
        sigmoid = sigmoid_reciprocal(Float32(1) + cute.exp(-gate))
        v = self._tanh(divide25(up))
        a = Float32(4) * t * sigmoid
        b = Float32(25) * v
        dg = ((Float32(1) - t * t) * sigmoid + a * (Float32(1) - sigmoid)) * b
        du = a * (Float32(1) - v * v)
        return (t * sigmoid) * (Float32(100) * v), dg, du


class CorrectedFused(Fused):
    """Reuse the corrected SiTU divisions for the wide RHT128 adjoint."""

    zero_safe = True
    _values = CorrectedDerivative._values


class Alternating(Hidden, Codec):
    """One warp group consumes the previous tile while its peer does MMA."""

    order_depth = 2
    glu_scratch_elems = 128 * 128
    beta = 4.0
    linear_beta = 25.0
    wide_exchange = False
    xor_exchange = True
    vpl = 16
    ptx_pairs = False
    _values = NVFP4SiTUKernel._values
    _tanh = NVFP4SiTUKernel._tanh
    exchange_column = Fused.exchange_column

    @cute.jit
    def store_glu(self, acc, coords, out, args, tile, wg, scratch):
        factors, eq, pre, sx, sw, tx, qw, tw = args
        qx = cute.make_tensor(
            out.iterator, cute.make_layout(self.experts * self.m * self.n)
        )
        factor = factors[0] * factors[1]
        tid = cute.arch.thread_idx()[0] % 128
        row0, col0 = tile[2] * self.m + tile[0] * 128, tile[1] * 128
        for half in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(cute.size(acc)):
                r, c = coords[i]
                if cutlass.const_expr(half == 0):
                    at = offset(row0 + r, col0 + c, self.n)
                    word = nvvm.inline_ptx_hl(
                        "ld.global.b32 {$w0}, [{$r0}];",
                        write_only_types=[Uint32],
                        read_only_args=[pre.iterator + at * 2],
                    )
                    g = Uint16(word).bitcast(BFloat16).to(Float32)
                    u = Uint16(word >> 16).bitcast(BFloat16).to(Float32)
                    _, dg, du = self._values(g, u)
                    dz = acc[i] * factor
                    val = (dz * dg) * eq[row0 + r]
                    acc[i] = (dz * du) * eq[row0 + r]
                else:
                    val = acc[i]
                scratch[r * 128 + self.exchange_column(r, c)] = val
            cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)
            for i in cutlass.range(0, 128 // self.vpl, unroll=1):
                idx = (i * 128 + tid) * self.vpl
                r, c = idx // 128, idx % 128
                a = cute.make_rmem_tensor(self.vpl, Float32)
                b = cute.make_rmem_tensor(self.vpl, Float32)
                for j in cutlass.range_constexpr(self.vpl):
                    a[j] = scratch[r * 128 + self.exchange_column(r, c + j)]
                    b[j] = scratch[(c + j) * 128 + self.exchange_column(c + j, r)]
                self.wide_eden(
                    a, sx, qx, tx, (row0 + r) * 2 * self.n + half * self.n + col0 + c
                )
                self.wide_eden(
                    b,
                    sw,
                    qw,
                    tw,
                    (tile[2] * 2 * self.n + half * self.n + col0 + r) * self.m
                    + tile[0] * 128
                    + c,
                )
            cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)


@dataclass(frozen=True)
class SlotGradient(Codec):
    """Compute dRoute, BF16 dY slots for dW, and the rotated dY for dHidden.

    One warp owns one physical row. Index holds the token validated at gather.
    Preserve the 32-column FP32 route-dot order. Exchange the rounded gradient
    in shared memory so each lane gets four neighbors for the 128-point RHT.
    """

    slots: int
    capacity: int
    width: int
    tokens: int
    pack: bool

    @cute.jit
    def __call__(self, dy, args, rows: Int32, d: Int32, stream):
        self.kernel(dy, args).launch(
            grid=(rows // 4, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, dy, args):
        index, weights, out, slots, dr = args[:5]
        if cutlass.const_expr(self.pack):
            signs, q, tmp = args[5:]
        warp = cute.arch.warp_idx()
        row = cute.arch.block_idx()[0] * 4 + warp
        lane = cute.arch.lane_idx()
        token = index[row]
        slot = row // self.capacity * self.slots + row % self.capacity
        total = Float32(0)
        valid = token >= 0 and token < self.tokens and row % self.capacity < self.slots
        weight = Float32(0)
        if valid:
            weight = weights[slot]
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((4, 128), stride=(128, 1))
        )
        for i in cutlass.range(0, self.width // 128, unroll=2):
            src = i * 128
            dst = row * self.width + src
            vals = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(4):
                offset = lane + 32 * j
                grad = Float32(0)
                if valid:
                    grad = dy[token * self.width + src + offset]
                    total += grad * Float32(out[dst + offset])
                value = BFloat16(grad * weight)
                slots[dst + offset] = value
                if cutlass.const_expr(self.pack):
                    scratch[warp, offset ^ j] = value.to(Float32)
            if cutlass.const_expr(self.pack):
                cute.arch.sync_warp()
                for j in cutlass.range_constexpr(4):
                    vals[j] = scratch[warp, (lane * 4 + j) ^ (lane // 8)]
                cute.arch.sync_warp()
                self.eden(vals, signs, q, tmp, dst + lane * 4)
        for level in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, 16 >> level)
        if lane == 0 and row % self.capacity < self.slots:
            dr[slot] = total


@dataclass(frozen=True)
class GatherGradient(Codec):
    """Gather after the stochastic token-wise RHT, including its scale bytes."""

    tokens: int
    native: bool
    row_major_input: bool = False

    @cute.jit
    def __call__(self, x, args, rows: Int32, d: Int32, stream):
        self.kernel(x, args, d).launch(
            grid=(rows // 4, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args, d: Int32):
        from_scales, index, q, to_scales = args
        row = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        token = index[row]
        for col in cutlass.range(cute.arch.lane_idx(), d // 16, 32, unroll=2):
            dst = row * (d // 16) + col
            bits = cutlass.Uint64(0)
            sf = cutlass.Uint8(0)
            if token >= 0 and token < self.tokens:
                src = token * (d // 16) + col
                bits = nvvm.inline_ptx_hl(
                    "ld.global.u64 {$w0}, [{$r0}];",
                    write_only_types=[cutlass.Uint64],
                    read_only_args=[x.iterator + src * 8],
                )
                if cutlass.const_expr(self.native and not self.row_major_input):
                    sf = from_scales[self.scale_offset(src * 16, d)]
                else:
                    sf = from_scales[src]
            nvvm.inline_ptx_hl(
                "st.global.u64 [{$r0}], {$r1};",
                read_only_args=[q.iterator + dst * 8, bits],
            )
            if cutlass.const_expr(self.native):
                to_scales[self.scale_offset(dst * 16, d)] = sf
            else:
                to_scales[dst] = sf


@dataclass(frozen=True)
class PackedGather(Codec):
    """Half a warp per slot. Four adjacent scale codes share one word."""

    tokens: int
    width: int

    @cute.jit
    def __call__(self, x, args, rows: Int32, d: Int32, stream):
        self.kernel(x, args).launch(
            grid=(rows // 8, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        from_scales, index, q, to_scales = args
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0] * 8 + tid // 16
        token = index[row]
        lane = tid % 16
        d = self.width
        for i in cutlass.range_constexpr((d + 255) // 256):
            col = lane + i * 16
            if col < d // 16:
                bits = cutlass.Uint64(0)
                if token >= 0 and token < self.tokens:
                    bits = nvvm.inline_ptx_hl(
                        "ld.global.u64 {$w0}, [{$r0}];",
                        write_only_types=[cutlass.Uint64],
                        read_only_args=[x.iterator + token * (d // 2) + col * 8],
                    )
                nvvm.inline_ptx_hl(
                    "st.global.u64 [{$r0}], {$r1};",
                    read_only_args=[q.iterator + row * (d // 2) + col * 8, bits],
                )
        for i in cutlass.range_constexpr((d + 1023) // 1024):
            col = lane + i * 16
            if col < d // 64:
                sf = Uint32(0)
                if token >= 0 and token < self.tokens:
                    sf = nvvm.inline_ptx_hl(
                        "ld.global.u32 {$w0}, [{$r0}];",
                        write_only_types=[Uint32],
                        read_only_args=[
                            from_scales.iterator
                            + self.scale_offset(token * d + col * 64, d)
                        ],
                    )
                nvvm.inline_ptx_hl(
                    "st.global.u32 [{$r0}], {$r1};",
                    read_only_args=[
                        to_scales.iterator + self.scale_offset(row * d + col * 64, d),
                        sf,
                    ],
                )
