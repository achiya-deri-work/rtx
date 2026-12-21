"""Experimental 64x768 normalized FP16 Gram solver for the sparse study.

Four warps own the four 32x32 quadrants of a matrix product. The independent
CTA keeps twelve X panels on chip, borrowing four of them for the polynomial
by saving their contents in registers. The two-CTA variant splits the long
dimension and exchanges FP32 partial Grams at each restart.
"""

from dataclasses import dataclass

import cutlass
from cutlass import Float16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm


@cute.jit
def _address(panel, row, word):
    # Eight 16-byte vectors per row. XOR swizzle in units of one vector.
    return panel * 2048 + row * 32 + (word ^ ((row & 7) * 4))


@cute.jit
def _tile(sm, panel, row, col, trans: cutlass.Constexpr):
    lane = cute.arch.lane_idx()
    addr = _address(panel, row + lane % 16, col // 2 + lane // 16 * 4)
    return _ldmatrix(sm, addr, trans)


@cute.jit
def _ldmatrix(sm, addr, trans: cutlass.Constexpr):
    ptr = (sm.iterator + addr).toint()
    if cutlass.const_expr(trans):
        a, b, c, d = nvvm.inline_ptx_hl(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[ptr],
        )
    else:
        a, b, c, d = nvvm.inline_ptx_hl(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[Uint32] * 4,
            read_only_args=[ptr],
        )
    return a, b, c, d


@cute.jit
def _mac(a, b0, b1, out, i: cutlass.Constexpr):
    out[i], out[i + 1], out[i + 2], out[i + 3] = nvvm.inline_ptx_hl(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{ {$w0}, {$w1}, {$w2}, {$w3} }, { {$r0}, {$r1}, {$r2}, {$r3} }, "
        "{ {$r4}, {$r5} }, { {$r6}, {$r7}, {$r8}, {$r9} };",
        write_only_types=[Float32] * 4,
        read_only_args=[*a, b0, b1, out[i], out[i + 1], out[i + 2], out[i + 3]],
    )


@cute.jit
def _product(sm, lhs, rhs, out, gram: cutlass.Constexpr):
    warp = cute.arch.warp_idx()
    row, col = (warp // 2) * 32, (warp % 2) * 32
    for k in cutlass.range_constexpr(0, 64, 16):
        for j in cutlass.range_constexpr(2):
            if cutlass.const_expr(gram):
                v0, v2, v1, v3 = _tile(sm, rhs, col + j * 16, k, False)
            else:
                v0, v1, v2, v3 = _tile(sm, rhs, k, col + j * 16, True)
            for i in cutlass.range_constexpr(2):
                a = _tile(sm, lhs, row + i * 16, k, False)
                _mac(a, v0, v1, out, i * 16 + j * 8)
                _mac(a, v2, v3, out, i * 16 + j * 8 + 4)


@cute.jit
def _pack(lo, hi):
    return nvvm.inline_ptx_hl(
        "cvt.rn.f16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Uint32],
        read_only_args=[hi, lo],
    )


@cute.jit
def _store(sm, dst, acc, residual, mode: cutlass.Constexpr):
    warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
    for i in cutlass.range_constexpr(16):
        row = warp // 2 * 32 + (i // 8) * 16 + (i % 2) * 8 + lane // 4
        word = warp % 2 * 16 + (i // 2 % 4) * 4 + lane % 4
        lo, hi = acc[2 * i], acc[2 * i + 1]
        if cutlass.const_expr(mode != "plain"):
            old = sm[_address(residual, row, word)]
            l = Float32(Uint16(old).bitcast(Float16))
            h = Float32(Uint16(old >> 16).bitcast(Float16))
            if cutlass.const_expr(mode == "z"):
                lo, hi = 2.0315 * lo - 4.775 * l, 2.0315 * hi - 4.775 * h
            else:
                lo, hi = lo + 3.4445 * l, hi + 3.4445 * h
        sm[_address(dst, row, word)] = _pack(lo, hi)


@cute.jit
def _mm(sm, lhs, rhs, dst, mode: cutlass.Constexpr):
    acc = cute.make_rmem_tensor(32, Float32)
    acc.fill(0.0)
    _product(sm, lhs, rhs, acc, False)
    cute.arch.sync_threads()
    _store(sm, dst, acc, rhs if cutlass.const_expr(mode == "right") else lhs, mode)
    cute.arch.sync_threads()


@cute.jit
def _solve(sm, base: cutlass.Constexpr, steps: cutlass.Constexpr):
    # Q is reset at each segment. RZ is distinct from R and Z.
    r, z, q, rz = base, base + 1, base + 2, base + 3
    for i in cutlass.range_constexpr(steps):
        _mm(sm, r, r, z, "z")
        if cutlass.const_expr(i == 0):
            lane = cute.arch.thread_idx()[0]
            for j in cutlass.range_constexpr(16):
                off = j * 128 + lane
                row = off // 32
                word = (off % 32) ^ ((row & 7) * 4)
                pair = sm[z * 2048 + off]
                lo = Float32(Uint16(pair).bitcast(Float16))
                hi = Float32(Uint16(pair >> 16).bitcast(Float16))
                lo += 3.4445 * Float32(row == word * 2)
                hi += 3.4445 * Float32(row == word * 2 + 1)
                sm[q * 2048 + off] = _pack(lo, hi)
            cute.arch.sync_threads()
        else:
            _mm(sm, q, z, q, "add")
        if cutlass.const_expr(i + 1 < steps):
            _mm(sm, r, z, rz, "add")
            _mm(sm, z, rz, r, "right")


@cute.jit
def _exchange(sm, acc, rank):
    # Push instead of remote loads. Both partners need the complete FP32 sum.
    thread = cute.arch.thread_idx()[0]
    peer = cute.arch.map_dsmem_ptr(sm.iterator + 6 * 2048, Int32(1) - rank)
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    for i in cutlass.range_constexpr(32):
        offset = i * 128 + thread
        nvvm.inline_ptx_hl(
            "st.shared::cluster.u32 [{$r0}], {$r1};",
            read_only_args=[(peer + offset).toint(), acc[i].bitcast(Uint32)],
        )
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    for i in cutlass.range_constexpr(32):
        acc[i] += sm[6 * 2048 + i * 128 + thread].bitcast(Float32)
    cute.arch.sync_threads()


@dataclass(frozen=True)
class ExpertGram:
    cluster: int
    # Number of polynomial iterations between Gram reconstructions.
    segments: tuple = (2, 2, 1)

    def __post_init__(self):
        if self.cluster not in (1, 2) or self.segments != (2, 2, 1):
            raise ValueError(
                "Expected one or two CTAs and the qualified restart schedule"
            )

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        self.kernel(x, args[0]).launch(
            grid=(n * self.cluster, 1, 1),
            block=(128, 1, 1),
            cluster=(self.cluster, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, x, y):
        t = cute.arch.thread_idx()[0]
        b = cute.arch.block_idx()[0]
        panels = cutlass.const_expr(12 // self.cluster)
        base = cutlass.const_expr(8 if self.cluster == 1 else 6)
        rank = b % self.cluster
        start = b // self.cluster * 24576 + rank * panels * 32
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32,
            cute.make_layout((base + 4) * 2048),
            byte_alignment=128,
        )
        for j in cutlass.range(panels * 4, unroll=1):
            row, w = j * 16 + t // 8, (t % 8) * 4
            p = row // 64
            r = row % 64
            src = x.iterator + start + r * 384 + p * 32 + w
            ptr = sm.iterator + _address(p, r, w)
            nvvm.inline_ptx_hl(
                "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
                read_only_args=[ptr.toint(), src],
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(4)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        for stage in cutlass.range_constexpr(len(self.segments)):
            acc = cute.make_rmem_tensor(32, Float32)
            acc.fill(0.0)
            for p in cutlass.range(panels, unroll=1):
                _product(sm, p, p, acc, True)
            saved = cute.make_rmem_tensor(64, Uint32)
            if cutlass.const_expr(self.cluster == 2):
                _exchange(sm, acc, rank)
            else:
                for i in cutlass.range_constexpr(64):
                    saved[i] = sm[base * 2048 + t + i * 128]
                cute.arch.sync_threads()
            _store(sm, base, acc, 0, "plain")
            cute.arch.sync_threads()
            _solve(sm, base, self.segments[stage])
            # Leave Q in the last slot until the other panels have consumed it.
            if cutlass.const_expr(self.cluster == 1):
                for i in cutlass.range_constexpr(48):
                    panel = cutlass.const_expr(i // 16 if i < 32 else 3)
                    sm[(base + panel) * 2048 + t + (i % 16) * 128] = saved[
                        panel * 16 + i % 16
                    ]
                cute.arch.sync_threads()
            for p in cutlass.range(panels, unroll=1):
                if p != base + 2:
                    _mm(sm, base + 2, p, p, "plain")
            if cutlass.const_expr(self.cluster == 1):
                # Swap the finished first panel for the last input. Multiply
                # the displaced panel before replacing Q by its output.
                for i in cutlass.range_constexpr(16):
                    off = t + i * 128
                    saved[i] = sm[off]
                    sm[off] = saved[32 + i]
                cute.arch.sync_threads()
                _mm(sm, base + 2, 0, base + 2, "plain")
                for i in cutlass.range_constexpr(16):
                    sm[t + i * 128] = saved[i]
                cute.arch.sync_threads()
        for j in cutlass.range(panels * 4, unroll=1):
            row, w = j * 16 + t // 8, t % 8 * 4
            p, r = row // 64, row % 64
            addr = _address(p, r, w)
            dst = y.iterator + start + r * 384 + p * 32 + w
            nvvm.inline_ptx_hl(
                "st.global.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[
                    dst,
                    sm[addr],
                    sm[addr + 1],
                    sm[addr + 2],
                    sm[addr + 3],
                ],
            )
