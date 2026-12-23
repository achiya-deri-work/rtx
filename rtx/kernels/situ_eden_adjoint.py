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
from .situ_eden import Codec, Fused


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
                tile[0] * 128 + coords[2 * j][0],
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

    return cute.compile(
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
def compile_hidden(m, h, k, alternating=False):
    cfg = pingpong_config(
        fp4=True, tile_k=256 if not alternating and k % 256 == 0 else 128
    )

    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def vector(t, n):
        return cute.runtime.make_fake_tensor(t, (n,), stride=(1,), assumed_align=4)

    cls = Alternating if alternating else Hidden
    kernel = cls(NVFP4Problem(m, h, k), cfg, outer_factor_mode="pair")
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
    return cute.compile(
        kernel,
        matrix(Float4E2M1FN, m, k),
        matrix(Float4E2M1FN, h, k),
        _fake_nvfp4_scales(m, k, cfg),
        _fake_nvfp4_scales(h, k, cfg),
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
    ptx_pairs = False
    emit = Fused.emit
    wide_exchange = False
    xor_exchange = True
    beta = 4.0
    linear_beta = 25.0
    _values = NVFP4SiTUKernel._values
    _tanh = NVFP4SiTUKernel._tanh
    exchange_column = Fused.exchange_column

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
        eq, pre, sx, sw, qx, tx, qw, tw = args
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        warps = self.threads // 32
        width = self.width
        lane = tid % 32
        if cutlass.const_expr(self.direction == "x"):
            for i in cutlass.range(
                0, width * 128 // (self.threads * self.vpl), unroll=1
            ):
                start = block * width * 128 + (i * self.threads + tid) * self.vpl
                row, col = start // h, start % h
                a = cute.make_rmem_tensor(self.vpl, Float32)
                b = cute.make_rmem_tensor(self.vpl, Float32)
                for j in cutlass.range_constexpr(self.vpl):
                    a[j], b[j] = self.pair(dz, pre, eq, row, col + j, h)
                self.emit(a, sx, qx, tx, row * 2 * h + col)
                self.emit(b, sx, qx, tx, row * 2 * h + h + col)
        else:
            row0 = block // (h // width) * 128
            col0 = block % (h // width) * width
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
                        self.eden(b, sw, qw, tw, (half * h + col0 + r) * m + row0 + c)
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
                    sr = r // 4 + 32 * (r % 4)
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
                            a[j] = scratch[half, (r + j) // 4 + 32 * ((r + j) % 4), c]
                        self.emit(a, sw, qw, tw, (half * h + col0 + c) * m + row0 + r)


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
        qx = cute.make_tensor(out.iterator, cute.make_layout(self.m * self.n))
        factor = factors[0] * factors[1]
        tid = cute.arch.thread_idx()[0] % 128
        row0, col0 = tile[0] * 128, tile[1] * 128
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
                    b, sw, qw, tw, (half * self.n + col0 + r) * self.m + row0 + c
                )
            cute.arch.barrier(barrier_id=6 + wg, number_of_threads=128)
