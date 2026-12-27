"""SM120 output projection adjoint. Decode O in the CTA and accumulate dY.T @ O."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .expert_gram import _ldmatrix
from .expert_gram_sym import _bf16_mac
from .mxfp8_saved import launch, store_bf4


@cute.jit
def _addr(row, col, width: cutlass.Constexpr):
    return ((row * width + col) // 2) ^ ((row & 7) * 4)


@cute.jit
def _decode(x, scale):
    pair = nvvm.inline_ptx_hl(
        "cvt.rn.bf16x2.e4m3x2 {$w0}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[Uint16(x)],
    )
    return nvvm.mul_bf16x2(pair, scale)


@dataclass(frozen=True)
class OutputDW:
    m: int
    n: int
    k: int
    wm: int
    wn: int
    stages: int = 2
    split: int = 1

    @cute.jit
    def __call__(self, a, args, tokens: Int32, width: Int32, stream):
        self.kernel(a, args, tokens, width).launch(
            grid=(width // self.m, width // self.n, self.split),
            block=(32 * self.wm * self.wn, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _load(self, sm, a, b, s, tile, w, x, y, slot):
        t = cute.arch.thread_idx()[0]
        threads = cutlass.const_expr(self.wm * self.wn * 32)
        base = slot * (self.m + self.n) * self.k // 2
        for i in cutlass.range_constexpr(self.m * self.k // 8 // threads):
            row = (t + i * threads) // (self.m // 8)
            col = (t % (self.m // 8)) * 8
            dst = sm.iterator + base + _addr(row, col, self.m)
            src = a.iterator + (tile * self.k + row) * w + x * self.m + col
            nvvm.inline_ptx_hl(
                "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
                read_only_args=[dst.toint(), src],
            )
        cute.arch.cp_async_commit_group()
        for i in cutlass.range_constexpr(self.n * self.k // 8 // threads):
            row = (t + i * threads) // (self.n // 8)
            col = (t % (self.n // 8)) * 8
            idx = (tile * self.k + row) * w + y * self.n + col
            u, v = nvvm.inline_ptx_hl(
                "ld.global.v2.u32 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[Uint32, Uint32],
                read_only_args=[b.iterator + idx],
            )
            sf = Int32(s[idx // 32]) << 7
            scale = sf | (sf << 16)
            dst = sm.iterator + base + self.m * self.k // 2 + _addr(row, col, self.n)
            nvvm.inline_ptx_hl(
                "st.shared.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[
                    dst.toint(),
                    _decode(u, scale),
                    _decode(u >> 16, scale),
                    _decode(v, scale),
                    _decode(v >> 16, scale),
                ],
            )

    @cute.jit
    def _compute(self, sm, slot, acc, ox, oy):
        base = slot * (self.m + self.n) * self.k // 2
        lane = cute.arch.lane_idx()
        for kk in cutlass.range_constexpr(0, self.k, 16):
            row = kk + lane % 16
            for j in cutlass.range_constexpr(self.n // self.wn // 16):
                addr = _addr(row, oy + j * 16 + lane // 16 * 8, self.n)
                b0, b1, b2, b3 = _ldmatrix(sm, base + self.m * self.k // 2 + addr, True)
                for i in cutlass.range_constexpr(self.m // self.wm // 16):
                    addr = _addr(row, ox + i * 16 + lane // 16 * 8, self.m)
                    a0, a2, a1, a3 = _ldmatrix(sm, base + addr, True)
                    idx = cutlass.const_expr((i * (self.n // self.wn // 16) + j) * 8)
                    _bf16_mac((a0, a1, a2, a3), b0, b1, acc, idx)
                    _bf16_mac((a0, a1, a2, a3), b2, b3, acc, idx + 4)

    @cute.kernel
    def kernel(self, a, args, tokens: Int32, w: Int32):
        b, s, c = args
        x, y, z = cute.arch.block_idx()
        warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
        ox = warp // self.wn * (self.m // self.wm)
        oy = warp % self.wn * (self.n // self.wn)
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32,
            cute.make_layout((self.m + self.n) * self.k * self.stages // 2),
            byte_alignment=128,
        )
        acc = cute.make_rmem_tensor(
            self.m * self.n // (self.wm * self.wn * 32), Float32
        )
        acc.fill(0.0)
        steps = tokens // (self.k * self.split)
        start = z * steps
        for p in cutlass.range_constexpr(self.stages - 1):
            self._load(sm, a, b, s, start + p, w, x, y, Int32(p))
        for k in cutlass.range(steps, unroll=1):
            nxt = k + self.stages - 1
            if nxt < steps:
                self._load(sm, a, b, s, start + nxt, w, x, y, nxt % self.stages)
            else:
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(self.stages - 2)
            cute.arch.sync_threads()
            self._compute(sm, k % self.stages, acc, ox, oy)
            # Every warp must finish reading this slot before any warp refills it.
            cute.arch.sync_threads()
        for i in cutlass.range_constexpr(self.m // self.wm // 16):
            for j in cutlass.range_constexpr(self.n // self.wn // 8):
                for q in cutlass.range_constexpr(2):
                    row = x * self.m + ox + i * 16 + q * 8 + lane // 4
                    col = y * self.n + oy + j * 8 + lane % 4 * 2
                    idx = cutlass.const_expr(
                        (i * (self.n // self.wn // 8) + j) * 4 + q * 2
                    )
                    c[(z * w + row) * w + col] = c.element_type(acc[idx])
                    c[(z * w + row) * w + col + 1] = c.element_type(acc[idx + 1])


@dataclass(frozen=True)
class ReduceDW:
    split: int

    @cute.jit
    def __call__(self, src, args, rows: Int32, width: Int32, stream):
        self.kernel(src, args[0], width).launch(
            grid=(width * width // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, src, dst, width: Int32):
        t = (cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]) * 4
        total = cute.make_rmem_tensor(4, Float32)
        total.fill(0.0)
        for i in cutlass.range_constexpr(self.split):
            v = nvvm.inline_ptx_hl(
                "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Float32] * 4,
                read_only_args=[src.iterator + t + i * width * width],
            )
            for j in cutlass.range_constexpr(4):
                total[j] += v[j]
        store_bf4(dst, t, total)


def schedule(tokens, width):
    """Use complete split-K tiles only when all partials fit in the pending dQ."""
    if (
        width not in (512, 768, 1024)
        or tokens < 4 * width
        or tokens * width >= 2**31
        or tokens % 128
    ):
        return None
    split = 8 if tokens >= width * 8 and tokens % 256 == 0 else 4
    if width == 512:
        return OutputDW(64, 32, 32, 2, 2, 2, split)
    if width == 768 or split == 4:
        return OutputDW(64, 64, 32, 2, 2, 2, split)
    return OutputDW(128, 64, 32, 2, 2, 2, split)


def weight_gradient(op, dy, o, scales, scratch, dst):
    # Reuse the dead prefix of the pending dQ buffer. Each split is one full
    # matrix and only the final result is rounded to BF16.
    launch(op, *dy.shape, dy, o, scales, scratch)
    launch(ReduceDW(op.split), *dy.shape, scratch, dst)
