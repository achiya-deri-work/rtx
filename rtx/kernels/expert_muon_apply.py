"""Direct BF16 Muon application on SM120, with FP32 accumulation."""

from dataclasses import dataclass

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .expert_adamw import fma, record_peak
from .expert_gram import _mac, _pack
from .expert_gram_sym import _addr32, _bf16_mac, _tile32
from .expert_muon import stream_read_f4, stream_write_f4
from .mxfp8_saved import store_bf4


@cute.jit
def _combine(lo, hi, old):
    left = Float32(Uint16(old).bitcast(BFloat16))
    right = Float32(Uint16(old >> 16).bitcast(BFloat16))
    # Lt rounds beta * X to FP32 before adding the accumulator. Contracting
    # this multiplication with the addition can change the final BF16 value.
    lo = lo + nvvm.inline_ptx_hl(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32],
        read_only_args=[Float32(3.4445), left],
    )
    hi = hi + nvvm.inline_ptx_hl(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32],
        read_only_args=[Float32(3.4445), right],
    )
    return nvvm.inline_ptx_hl(
        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Uint32],
        read_only_args=[hi, lo],
    )


@dataclass(frozen=True)
class BF16Apply:
    """Apply Z X + a X or X Z + a X in physical storage order.

    Each warp computes a 32x32 subtile. Gate/up reuses Z over 128 columns
    with eight warps. Down uses a 64x64 CTA with four warps.
    """

    down: bool
    columns: int = 2
    stages: int = 4
    publish_unroll: int = 0
    min_blocks: int = 0

    single_barrier: bool = False
    pair_mode: str = ""
    hidden: int = 256
    width: int = 768
    collect_peaks: bool = True
    vector_store: bool = False

    @property
    def split_down(self):
        return False

    def __post_init__(self):
        if self.hidden not in (128, 256) or self.width not in (512, 768, 1024):
            raise ValueError("Unsupported expert geometry")
        if (self.hidden, self.width) != (256, 768) and self.pair_mode:
            raise ValueError("Paired transforms require H256 D768")
        if self.pair_mode not in ("", "cast", "apply") or (
            self.pair_mode == "cast" and self.publish_unroll
        ):
            raise ValueError("Invalid paired application mode")
        if self.single_barrier and self.stages < 3:
            raise ValueError("Overlapped copies require at least three stages")
        if self.vector_store and (self.columns != 2 or self.publish_unroll or self.pair_mode):
            raise ValueError("Vector stores require a non-publishing 64x128 BF16 tile")
        if self.min_blocks not in (0, 2, 3):
            raise ValueError("Invalid apply launch bound")
        if self.publish_unroll not in (0, 2, 4, 8) or (
            self.publish_unroll and self.columns != 2
        ):
            raise ValueError("Publication needs a complete 128-element peak group")
        if self.columns not in (1, 2) or self.stages not in (3, 4):
            raise ValueError(
                "Expected one or two 64-column panels and three or four stages"
            )

    @cute.jit
    def __call__(self, x, args, n: Int32, d: Int32, stream):
        grid = (self.width * self.hidden // (4096 * self.columns), n, 1)
        block = (128 * self.columns, 1, 1)
        if cutlass.const_expr(self.min_blocks > 0):
            self.kernel(x, args[0], args[1:]).launch(
                grid=grid,
                block=block,
                stream=stream,
                max_number_threads=block,
                min_blocks_per_mp=self.min_blocks,
            )
        else:
            self.kernel(x, args[0], args[1:]).launch(
                grid=grid, block=block, stream=stream
            )

    @cute.jit
    def load(
        self, sm, x, off, stride: cutlass.Constexpr, slot, left: cutlass.Constexpr
    ):
        threads = cutlass.const_expr(128 * self.columns)
        for v in cutlass.range_constexpr(256 // threads):
            i = v * threads + cute.arch.thread_idx()[0]
            row, col = i // 8, i % 8 * 4
            if cutlass.const_expr(left):
                row, col = i // 4, i % 4 * 4
            nvvm.inline_ptx_hl(
                "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
                read_only_args=[
                    (sm.iterator + _addr32(slot, row, col, left)).toint(),
                    x.iterator + off + row * stride + col,
                ],
            )

    @cute.jit
    def panel(self, sm, lhs, rhs, row, col, acc):
        for k in cutlass.range_constexpr(0, 32, 16):
            a = cute.make_rmem_tensor((2, 4), Uint32)
            for i in cutlass.range_constexpr(2):
                a[i, 0], a[i, 1], a[i, 2], a[i, 3] = _tile32(
                    sm, lhs, row + 16 * i, k, False, True
                )
            for j in cutlass.range_constexpr(2):
                b0, b1, b2, b3 = _tile32(sm, rhs, k, col + 16 * j, True, False)
                for i in cutlass.range_constexpr(2):
                    f = (a[i, 0], a[i, 1], a[i, 2], a[i, 3])
                    if cutlass.const_expr(self.pair_mode == "apply"):
                        _mac(f, b0, b1, acc, (i * 2 + j) * 8)
                        _mac(f, b2, b3, acc, (i * 2 + j) * 8 + 4)
                    else:
                        _bf16_mac(f, b0, b1, acc, (i * 2 + j) * 8)
                        _bf16_mac(f, b2, b3, acc, (i * 2 + j) * 8 + 4)

    @cute.kernel
    def kernel(self, x, y, outputs):
        tile, b, _ = cute.arch.block_idx()
        warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
        nr = cutlass.const_expr((self.width if self.down else self.hidden) // 64)
        nc = cutlass.const_expr((self.hidden if self.down else self.width) // 64)
        r = tile // (nc // self.columns)
        c = tile % (nc // self.columns) * self.columns
        wr = warp // (self.columns * 2) * 2
        wc = warp % (self.columns * 2) * 2
        row = wr % 4 * 16
        col = wc % 4 * 16
        sm = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32,
            cute.make_layout(1024 * self.stages * (1 + self.columns)),
            byte_alignment=128,
        )
        acc = cute.make_rmem_tensor(32, Float32)
        acc.fill(0.0)
        old = cute.make_rmem_tensor(16, Uint32)
        old.fill(0)
        prefetched = cute.make_rmem_tensor((8, 4), Float32)
        panels = cutlass.const_expr(self.hidden // 32)
        for t in cutlass.range_constexpr(self.stages + panels - 1):
            # Start the panel pipeline first. Only the fully unrolled publisher
            # can index all eight master vectors statically in registers.
            if cutlass.const_expr(self.publish_unroll == 8 and t == 1):
                for part in cutlass.range_constexpr(8):
                    pos = (
                        b * (self.hidden * self.width)
                        + (r * 64 + part * 8 + warp) * nc * 64
                        + c * 64
                        + lane * 4
                    )
                    if cutlass.const_expr(self.split_down):
                        # Inverse of FullMomentum's lookahead mapping. Each CTA
                        # publishes one 64x128 half of the physical down bank.
                        pos = ((b // 2 * self.width + r * 64 + part * 8 + warp)
                               * 256 + b % 2 * 128 + lane * 4)
                    raw = stream_read_f4(outputs[0], pos)
                    for j in cutlass.range_constexpr(4):
                        prefetched[part, j] = raw[j]
            # With a spare panel, the barrier before issuing a new copy
            # protects both the current read and the previous panel's reuse.
            if cutlass.const_expr(self.single_barrier and t >= self.stages - 1):
                cute.arch.cp_async_wait_group(self.stages - 2)
                cute.arch.sync_threads()
            if cutlass.const_expr(t < panels):
                slot = t % self.stages * (1 + self.columns)
                self.load(
                    sm,
                    x,
                    (b * nr + r) * (self.hidden * 32) + t * 16,
                    self.hidden // 2,
                    slot,
                    True,
                )
                for j in cutlass.range_constexpr(self.columns):
                    self.load(
                        sm,
                        y,
                        b * nc * (self.hidden * 32) + t * 1024 * nc + (c + j) * 32,
                        32 * nc,
                        slot + 1 + j,
                        False,
                    )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(t >= self.stages - 1):
                if cutlass.const_expr(not self.single_barrier):
                    cute.arch.cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                base = (t + 1) % self.stages * (1 + self.columns)
                lhs = base + wr // 4
                rhs = base + 1 + wc // 4
                if cutlass.const_expr(self.pair_mode != "apply"):  # noqa: SIM102
                    # The original X tile passes through shared memory once.
                    # Preserve it in registers for the residual term.
                    if (
                        2 * c + wc // 2
                        if cutlass.const_expr(self.down)
                        else 2 * r + wr // 2
                    ) == t - self.stages + 1:
                        for i in cutlass.range_constexpr(2):
                            for j in cutlass.range_constexpr(2):
                                p = (i * 2 + j) * 4
                                old[p], old[p + 1], old[p + 2], old[p + 3] = _tile32(
                                    sm,
                                    lhs if cutlass.const_expr(self.down) else rhs,
                                    (row if cutlass.const_expr(self.down) else row % 32)
                                    + i * 16,
                                    (col % 32 if cutlass.const_expr(self.down) else col)
                                    + j * 16,
                                    False,
                                    self.down,
                                )
                self.panel(sm, lhs, rhs, row, col, acc)
                if cutlass.const_expr(
                    not self.single_barrier and t < self.stages + panels - 2
                ):
                    cute.arch.sync_threads()
        if cutlass.const_expr(self.publish_unroll != 0 or self.vector_store):
            # Stage the rounded direction in the now-dead operand panels.
            # One warp can then update a full contiguous 128-element group.
            cute.arch.sync_threads()
        for i in cutlass.range_constexpr(16):
            u = wr * 16 + i // 8 * 16 + i % 2 * 8 + lane // 4
            v = wc * 8 + i // 2 % 4 * 4 + lane % 4
            if cutlass.const_expr(self.pair_mode == "apply"):
                # The pair polynomial includes its diagonal. The result
                # still crosses the usual BF16 publication boundary.
                value = nvvm.inline_ptx_hl(
                    "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                    write_only_types=[Uint32],
                    read_only_args=[acc[2 * i + 1], acc[2 * i]],
                )
            else:
                value = _combine(acc[2 * i], acc[2 * i + 1], old[i])
                if cutlass.const_expr(self.pair_mode == "cast"):
                    value = _pack(
                        Float32(Uint16(value).bitcast(BFloat16)),
                        Float32(Uint16(value >> 16).bitcast(BFloat16)),
                    )
            if cutlass.const_expr(self.publish_unroll != 0 or self.vector_store):
                sm[u * 64 + (v ^ ((u % 8) * 4))] = value
            else:
                outputs[0][
                    b * (self.hidden * self.width // 2)
                    + (r * 64 + u) * nc * 32
                    + c * 32
                    + v
                ] = value
        if cutlass.const_expr(self.vector_store):
            # Regroup MMA fragments in the retired operand space. A half warp
            # owns a full 128-element row, with eight BF16 values per lane.
            cute.arch.sync_threads()
            tid = cute.arch.thread_idx()[0]
            for j in cutlass.range_constexpr(4):
                u = j * 16 + tid // 16
                v = tid % 16 * 4
                addr = sm.iterator + u * 64 + (v ^ ((u % 8) * 4))
                start = b * (self.hidden * self.width // 2) + (r * 64 + u) * nc * 32
                words = nvvm.inline_ptx_hl(
                    "ld.shared.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[addr.toint()],
                )
                nvvm.inline_ptx_hl(
                    "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                    read_only_args=[outputs[0].iterator + start + c * 32 + v, *words],
                )
        if cutlass.const_expr(self.publish_unroll != 0):
            cute.arch.sync_threads()
            self.publish(prefetched, sm, b, r, c, nc, *outputs)

    @cute.jit
    def publish(
        self,
        prefetched,
        sm,
        b,
        r,
        c,
        nc: cutlass.Constexpr,
        master,
        model,
        peaks,
        rates,
    ):
        warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
        for t in cutlass.range(8, unroll=self.publish_unroll):
            u = t * 8 + warp
            pos = (
                b * (self.hidden * self.width)
                + (r * 64 + u) * nc * 64
                + c * 64
                + lane * 4
            )
            w = cute.make_rmem_tensor(4, Float32)
            if cutlass.const_expr(self.publish_unroll == 8):
                for j in cutlass.range_constexpr(4):
                    w[j] = prefetched[t, j]
            else:
                raw = stream_read_f4(master, pos)
                for j in cutlass.range_constexpr(4):
                    w[j] = raw[j]
            off = u * 64 + ((lane * 2) ^ ((u % 8) * 4))
            step = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(2):
                packed = sm[off + j]
                step[2 * j] = Float32(Uint16(packed).bitcast(BFloat16))
                step[2 * j + 1] = Float32(Uint16(packed >> 16).bitcast(BFloat16))
            values = cute.make_rmem_tensor(4, Float32)
            for j in cutlass.range_constexpr(4):
                values[j] = fma(rates[1], step[j], w[j] * rates[0])
            stream_write_f4(master, pos, values)
            store_bf4(model, pos, values)
            if cutlass.const_expr(self.collect_peaks):
                record_peak(values, peaks, pos)
