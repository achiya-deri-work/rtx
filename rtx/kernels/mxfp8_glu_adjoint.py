"""Down dX GEMM with saved SwiGLU derivative and both packed gradient orientations."""

from functools import lru_cache

import cutlass
from cutlass import BFloat16, Float8E4M3FN, Float8E8M0FNU, Float32, Uint8, cute

from ..configs.mxfp8 import MXFP8GemmConfig
from .mxfp8 import MXFP8Problem
from .mxfp8_gemm import MXFP8GemmKernel
from .mxfp8_saved import decode, sigmoid, store4


class Adjoint(MXFP8GemmKernel):
    def __init__(self, problem, config, packed):
        super().__init__(problem, config)
        self.glu = True
        self.glu_interleaved_operands = True
        self.packed = packed

    @cute.jit
    def _glu_epilogue(
        self,
        storage,
        acc,
        coords,
        dp,
        aux,
        block_m,
        block_n,
        tidx,
        tma_out,
        tma_out_tensor,
        out_layout,
        work_slot,
    ):
        saved, codes, sdp, dpt, sdpt = aux
        m, h = self.problem.m, self.problem.n
        tm, tn = self.config.tile_m, self.config.tile_n
        workers = self.config.num_mma_warps * 32
        # One output tile per CTA. At K128 two input stages each
        # hold exactly one BF16 plane. Retire all consumers first.
        cute.arch.sync_threads()
        layout = cute.make_layout((tm * tn,))
        raw = cute.make_layout((2 * tm * tn,))
        ga = cute.make_tensor(
            cute.recast_ptr(storage.a.get_tensor(raw).iterator, dtype=BFloat16), layout
        )
        gb = cute.make_tensor(
            cute.recast_ptr(storage.b.get_tensor(raw).iterator, dtype=BFloat16), layout
        )
        if tidx < workers:
            for i in cutlass.range_constexpr(cute.size(acc)):
                row, col = coords[i][0], coords[i][1]
                index = row * (2 * h) + col
                if cutlass.const_expr(self.packed):
                    g = decode(saved, codes, index, True)
                    u = decode(saved, codes, index + h, True)
                else:
                    g = Float32(saved[index])
                    u = Float32(saved[index + h])
                dh = Float32(BFloat16(acc[i]))
                sig = sigmoid(g)
                dg = dh * u * sig * (1.0 + g * (1.0 - sig))
                du = dh * (g * sig)
                r, c = row % tm, col % tn
                addr = r * tn + (c ^ (r % 32))
                ga[addr] = BFloat16(dg)
                gb[addr] = BFloat16(du)
        cute.arch.sync_threads()
        if tidx < workers:
            lane = cute.arch.lane_idx()
            for it in cutlass.range(tm * tn // (4 * workers), unroll=2):
                pos = (it * workers + tidx) * 4
                for axis in cutlass.range_constexpr(2):
                    a = cute.make_rmem_tensor((4,), Float32)
                    b = cute.make_rmem_tensor((4,), Float32)
                    for j in cutlass.range_constexpr(4):
                        if cutlass.const_expr(axis == 0):
                            r, c = pos // tn, pos % tn + j
                        else:
                            r, c = pos % tm + j, pos // tm
                        addr = r * tn + (c ^ (r % 32))
                        a[j] = Float32(ga[addr])
                        b[j] = Float32(gb[addr])
                    if cutlass.const_expr(axis == 0):
                        dst = (
                            (block_m * tm + pos // tn) * (2 * h)
                            + block_n * tn
                            + pos % tn
                        )
                        store4(a, dp, sdp, dst, dst // 32, lane)
                        store4(b, dp, sdp, dst + h, (dst + h) // 32, lane)
                    else:
                        dst = (block_n * tn + pos // tm) * m + block_m * tm + pos % tm
                        store4(a, dpt, sdpt, dst, dst // 32, lane)
                        store4(b, dpt, sdpt, dst + h * m, (dst + h * m) // 32, lane)
        cute.arch.sync_threads()


@lru_cache(maxsize=64)
def compile_adjoint(m, h, o, packed, tile):
    if tile != "128x128" or any(d <= 0 or d % 128 for d in (m, h, o)):
        raise ValueError("Fused SwiGLU requires full 128x128 tiles")
    tm = tn = 128
    config = MXFP8GemmConfig(
        tile_m=tm,
        tile_n=tn,
        atom_layout_m=tm // 32,
        atom_layout_n=2,
        epilogue="direct",
        store_vec=1,
        stages=2,
    )
    op = Adjoint(MXFP8Problem(m, h, o), config, packed)

    def matrix(t, r, c):
        return cute.runtime.make_fake_tensor(t, (r, c), stride=(c, 1), assumed_align=16)

    def vector(t, n):
        return cute.runtime.make_fake_tensor(t, (n,), stride=(1,), assumed_align=16)

    data = vector(Uint8, 2 * m * h)
    codes = vector(Uint8, 2 * m * h // 32)
    aux = (
        data if packed else vector(BFloat16, 2 * m * h),
        codes if packed else vector(Uint8, m * h // 32),
        codes,
        data,
        codes,
    )
    return cute.compile(
        op,
        matrix(Float8E4M3FN, m, o),
        matrix(Float8E4M3FN, h, o),
        matrix(Float8E8M0FNU, m, o // 32),
        matrix(Float8E8M0FNU, h, o // 32),
        data,
        aux,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
