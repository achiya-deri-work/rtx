"""Warp reductions and expert-major order statistics for pooled hard routing."""

from functools import lru_cache

import cutlass
from cutlass import Float32, Int32, Int64, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .routing_selection import ByteQuantileKernel, FusedPrices, WarpQuantileKernel
from .routing_topk import SelectRows


class RepairMax(SelectRows):
    def __init__(self, e, threads, skip, fast, pools, bonus, after, amp):
        width = 1 << (e - 1).bit_length()
        super().__init__(width, 32, threads, repair=True)
        self.padded = width != e
        self.skip, self.fast, self.pools = skip, fast, pools
        self.bonus, self.after, self.amp = bonus, after, amp

    @cute.jit
    def maxima(self, keys, lane):
        # Count matches and sum their IDs in one reduction. At most 128
        # terms, each ID <= 127. The low 16 bits cannot carry into count.
        left = cute.make_rmem_tensor(self.items, Uint32)
        for j in cutlass.range_constexpr(self.items):
            left[j] = keys[j]
        chosen = Int32(0)
        score = Float32(float("-inf"))
        fallback = Int32(0)
        for r in cutlass.range_constexpr(4):
            best = left[0]
            for j in cutlass.range_constexpr(1, self.items):
                best = max(best, left[j])
            best = nvvm.inline_ptx_hl(
                "redux.sync.max.u32 {$w0}, {$r0}, 0xffffffff;",
                write_only_types=[Uint32],
                read_only_args=[best],
            )
            hits = Int32(0)
            for j in cutlass.range_constexpr(self.items):
                hit = left[j] == best
                hits += Int32(65536 + lane + 32 * j) if hit else Int32(0)
                left[j] = Uint32(0x007FFFFF) if hit else left[j]
            total = nvvm.inline_ptx_hl(
                "redux.sync.add.s32 {$w0}, {$r0}, 0xffffffff;",
                write_only_types=[Int32],
                read_only_args=[hits],
            )
            # Signed zeros are equal in the final sort. Keep its exact order.
            bits = best ^ Uint32(0x80000000) if best >= Uint32(0x80000000) else ~best
            if cutlass.const_expr(self.skip):
                # Masked entries produce -inf gains and are never eligible.
                if best != Uint32(0x007FFFFF):
                    fallback |= Int32(((total >> 16) != 1) | ((bits << 1) == 0))
            else:
                fallback |= Int32(((total >> 16) != 1) | ((bits << 1) == 0))
            if lane == r:
                chosen = total & 127
                score = bits.bitcast(Float32)
        return chosen, score, fallback

    @cute.kernel
    def kernel(self, src, values, ids, n: Int32, e: Int32, k: Int32):
        scores, tie, current, loads, phase = src
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0] * (self.threads // 32) + tid // 32
        lane = tid % 32
        rows = n // self.pools
        offset = row // rows * e
        capacity = rows * 4 // e
        scale = Float32(1)
        if cutlass.const_expr(self.amp > 0):  # noqa: SIM102
            if phase[0] >= self.after:
                scale = Float32(self.amp)
        held = cute.make_rmem_tensor(4, Int32)
        active = Int32(0)
        for j in cutlass.range_constexpr(4):
            held[j] = Int32(current[row * 4 + j]) - offset
            if cutlass.const_expr(self.skip):
                # A bit mask aliases valid expert IDs when e is not a power of two.
                if cutlass.const_expr(self.padded):
                    local = held[j] if Uint32(held[j]) < Uint32(e) else Int32(0)
                else:
                    local = held[j] & (e - 1)
                active |= Int32(loads[offset + local] > capacity)
        if active != 0 or cutlass.const_expr(not self.skip):
            keys = cute.make_rmem_tensor(self.items, Uint32)
            vals = cute.make_rmem_tensor(self.items, Float32)
            for j in cutlass.range_constexpr(self.items):
                col = lane + j * 32
                if cutlass.const_expr(self.padded):
                    eligible = (col < e) & (loads[offset + cutlass.min(col, e - 1)] < capacity)
                else:
                    eligible = loads[offset + col] < capacity
                for i in cutlass.range_constexpr(4):
                    eligible = eligible & (held[i] != col)
                x = Float32(float("-inf"))
                if eligible:
                    x = scores[row * e + col] + tie[(row % rows) * e + col] * scale
                    if cutlass.const_expr(self.bonus > 0):
                        # Ranking bias only. Quotas and valid destinations stay exact.
                        left = Float32(capacity - Int32(loads[offset + col]))
                        log_slots = nvvm.inline_ptx_hl(
                            "lg2.approx.f32 {$w0}, {$r0};",
                            write_only_types=[Float32],
                            read_only_args=[left],
                        )
                        x += Float32(self.bonus / 1000.0) * log_slots
                vals[j] = x
                bits = x.bitcast(Uint32)
                key = (~bits) if (bits >> 31) != 0 else bits ^ Uint32(0x80000000)
                # Padding must sort below masked entries even on the tie fallback.
                if cutlass.const_expr(self.padded):
                    keys[j] = key if col < e else Uint32(0)
                else:
                    keys[j] = key
            if cutlass.const_expr(self.fast):
                chosen, score, fallback = self.maxima(keys, lane)
                if fallback == 0:
                    if lane < 4:
                        # The sum of IDs for a masked -inf tie is arbitrary.
                        ids[row * 4 + lane] = Int64(chosen if chosen < e else 0)
                        values[row * 4 + lane] = score
                else:
                    self._finish(keys, vals, values, ids, n, k, tid, lane, row)
            else:
                self._finish(keys, vals, values, ids, n, k, tid, lane, row)
        else:
            if lane < 4:
                ids[row * 4 + lane] = Int64(0)
                values[row * 4 + lane] = Float32(float("-inf"))


@lru_cache(maxsize=24)
def compile_max(e, threads, skip, fast, pools, device, bonus, after, amp):
    def spec(dtype):
        return cute.runtime.make_fake_tensor(
            dtype,
            (cute.sym_int32(),),
            stride=(1,),
            assumed_align=4 if dtype == Float32 else 8,
        )

    return cute.compile(
        RepairMax(e, threads, skip, fast, pools, bonus, after, amp),
        (spec(Float32), spec(Float32), spec(Int64), spec(Int64), spec(Int64)),
        spec(Float32),
        spec(Int64),
        Int32(1),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


class GroupPrices(FusedPrices):
    def __init__(self, n, e, b):
        self.rows = WarpQuantileKernel(
            n, e, 4, 256, pool_rows=n // b, expert_major=True
        )
        self.columns = ByteQuantileKernel(
            n // b,
            1,
            n * 4 // (e * b),
            512 if n // b >= 4096 else 256,
            True,
            True,
            True,
            pools=b * e,
        )


@lru_cache(maxsize=32)
def compile_prices(n, e, b, device):
    def tensor(count):
        return cute.runtime.make_fake_tensor(
            Float32, (count,), stride=(1,), assumed_align=4
        )

    return cute.compile(
        GroupPrices(n, e, b),
        tensor(n * e),
        tensor(b * e),
        tensor(n * e),
        tensor(b * e),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
