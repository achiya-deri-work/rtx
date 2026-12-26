"""Warp and block selection for detached FP32 routing scores and masked proposals.

Match CUDA topk's radix partition followed by a 32-slot bitonic sort or
a stable sort for longer proposal lists. The solver supplies finite scores
and -inf masks. Specialize only on power-of-two widths and CTA geometry.
"""
from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass.experimental.primitives import nvvm_wrapper as nvvm


class SelectRows:
    def __init__(self, width, slots, threads, repair=False, pool_rows=0, segmented=False):
        self.repair = repair
        self.segmented = segmented
        self.pool_rows = pool_rows
        self.items = width // 32
        self.levels = width.bit_length() - 1
        self.banks = slots // 32
        self.sort_levels = slots.bit_length() - 1
        self.threads = threads

    @cute.jit
    def __call__(self, src, values, ids, n: Int32, e: Int32, k: Int32, stream):
        self.kernel(src, values, ids, n, e, k).launch(
            grid=(cute.ceil_div(n, self.threads // 32), 1, 1),
            block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _cutoff(self, keys, lane, k):
        # The old bank remains live for both sides of a cross-bank compare.
        ordered = cute.make_rmem_tensor((self.items,), Uint32)
        updated = cute.make_rmem_tensor((self.items,), Uint32)
        for i in cutlass.range_constexpr(self.items):
            ordered[i] = keys[i]
        for level in cutlass.range_constexpr(self.levels):
            for j in cutlass.range_constexpr(level + 1):
                offset = 1 << (level - j)
                for i in cutlass.range_constexpr(self.items):
                    x = ordered[i]
                    if cutlass.const_expr(offset < 32):
                        other = cute.arch.shuffle_sync_bfly(x, offset)
                    else:
                        other = ordered[i ^ (offset // 32)]
                    pos = lane + 32 * i
                    high = ((pos & (2 << level)) == 0) == ((pos & offset) == 0)
                    updated[i] = max(x, other) if high else min(x, other)
                for i in cutlass.range_constexpr(self.items):
                    ordered[i] = updated[i]
        pivot = ordered[0]
        for i in cutlass.range_constexpr(1, self.banks):
            if k > 32 * i:
                pivot = ordered[i]
        return cute.arch.shuffle_sync(pivot, (k - 1) % 32)

    @cute.jit
    def _sort_short(self, v, idx, lane):
        # Repair always has exactly 16 valid entries, including masked
        # -inf. Its only comparison with padding is the stride-16 layer,
        # where every valid entry stays in the low half.
        for level in cutlass.range_constexpr(5):
            for j in cutlass.range_constexpr(level + 1):
                offset = 1 << (level - j)
                if cutlass.const_expr(not self.repair or offset < 16):
                    pv = cute.arch.shuffle_sync_bfly(v, offset)
                    pi = cute.arch.shuffle_sync_bfly(idx, offset)
                    lower = (lane & offset) == 0
                    if cutlass.const_expr(self.repair):
                        before = (v > pv) if lower else (pv > v)
                    else:
                        before = ((v > pv and idx >= 0) or pi < 0) if lower else ((pv > v and pi >= 0) or idx < 0)
                    if before == ((lane & (2 << level)) != 0):
                        v = pv
                        idx = pi
        return v, idx

    @cute.jit
    def _sort_long(self, vals, indices, lane):
        # Sort ties by position *after* radix gather. Keep the original
        # expert index in the low seven bits. Padding follows valid -inf.
        next_vals = cute.make_rmem_tensor((self.banks,), Float32)
        next_ids = cute.make_rmem_tensor((self.banks,), Int32)
        for i in cutlass.range_constexpr(self.banks):
            pos = lane + 32 * i
            indices[i] = (pos << 7) + (indices[i] & 127)
        for level in cutlass.range_constexpr(self.sort_levels):
            for j in cutlass.range_constexpr(level + 1):
                offset = 1 << (level - j)
                for i in cutlass.range_constexpr(self.banks):
                    v, idx = vals[i], indices[i]
                    if cutlass.const_expr(offset < 32):
                        pv = cute.arch.shuffle_sync_bfly(v, offset)
                        pi = cute.arch.shuffle_sync_bfly(idx, offset)
                    else:
                        pv, pi = vals[i ^ (offset // 32)], indices[i ^ (offset // 32)]
                    pos = lane + 32 * i
                    first = ((pos & (2 << level)) == 0) == ((pos & offset) == 0)
                    before = (v > pv) | ((v == pv) & (idx < pi))
                    next_vals[i] = v if first == before else pv
                    next_ids[i] = idx if first == before else pi
                for i in cutlass.range_constexpr(self.banks):
                    vals[i], indices[i] = next_vals[i], next_ids[i]

    @cute.kernel
    def kernel(self, src, values, ids, n: Int32, e: Int32, k: Int32):
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        lane = tid % 32
        row = block * (self.threads // 32) + tid // 32
        if cutlass.const_expr(self.repair):
            offset = Int32(0)
            local = row
            active = row < n
            if cutlass.const_expr(self.segmented):
                source, tie, current, deficit, sequence, positions, cu = src
                if row < n:
                    offset = Int32(sequence[row]) * e
                    local = Int32(positions[row])
                    active = row < cu[cute.size(cu) - 1]
            else:
                source, tie, current, deficit = src
            if cutlass.const_expr(self.pool_rows > 0):
                offset = (row // self.pool_rows) * e
                local = row % self.pool_rows
            held = cute.make_rmem_tensor((4,), Int32)
            held.fill(-1)
            if row < n:
                for j in cutlass.range_constexpr(4):
                    held[j] = Int32(current[row * 4 + j])
        keys = cute.make_rmem_tensor((self.items,), Uint32)
        scores = cute.make_rmem_tensor((self.items,), Float32)
        for i in cutlass.range_constexpr(self.items):
            col = lane + i * 32
            x = Float32(float('-inf'))
            if row < n and col < e:
                if cutlass.const_expr(self.repair):
                    eligible = active & (deficit[offset + col] > 0)
                    for j in cutlass.range_constexpr(4):
                        eligible = eligible & (held[j] != offset + col)
                    if eligible:
                        x = source[row * e + col] + tie[local * e + col]
                else:
                    x = src[row * e + col]
            scores[i] = x
            # Radix selection distinguishes signed zeros, unlike QB quantiles.
            bits = nvvm.inline_ptx_hl('mov.b32 {$w0}, {$r0};', write_only_types=[Uint32], read_only_args=[x])
            key = (~bits) if (bits >> Uint32(31)) != 0 else bits ^ Uint32(0x80000000)
            keys[i] = key if col < e else Uint32(0)
        self._finish(keys, scores, values, ids, n, k, tid, lane, row)

    @cute.jit
    def _finish(self, keys, scores, values, ids, n, k, tid, lane, row):
        if cutlass.const_expr(self.repair):
            # Late in repair the 16th score is often known. The ordered
            # key for -inf is above padding and below every finite score.
            kth = Uint32(0x007fffff)
            finite = Int32(0)
            for i in cutlass.range_constexpr(self.items):
                finite += Int32(cute.arch.popc(cute.arch.vote_ballot_sync(keys[i] > kth)))
            if finite >= 16:
                kth = self._cutoff(keys, lane, k)
        else:
            kth = self._cutoff(keys, lane, k)
        gt = cute.make_rmem_tensor((self.items,), Uint32)
        eq = cute.make_rmem_tensor((self.items,), Uint32)
        equal_base = Int32(0)
        for i in cutlass.range_constexpr(self.items):
            gt[i] = Uint32(cute.arch.vote_ballot_sync(keys[i] > kth))
            eq[i] = Uint32(cute.arch.vote_ballot_sync(keys[i] == kth))
            equal_base += Int32(cute.arch.popc(gt[i]))
        smem = cutlass.memory.SmemAllocator()
        packed = smem.allocate_tensor(Int32, cute.make_layout((self.threads * self.banks,)))
        base = (tid - lane) * self.banks
        prior = (Uint32(1) << Uint32(lane)) - Uint32(1)
        greater_base = Int32(0)
        for i in cutlass.range_constexpr(self.items):
            a = greater_base + Int32(cute.arch.popc(gt[i] & prior))
            b = equal_base + Int32(cute.arch.popc(eq[i] & prior))
            dest = a if keys[i] > kth else b
            if keys[i] >= kth and dest < k:
                packed[base + dest] = lane + i * 32
            greater_base += Int32(cute.arch.popc(gt[i]))
            equal_base += Int32(cute.arch.popc(eq[i]))
        cute.arch.sync_warp()
        vals = cute.make_rmem_tensor((self.banks,), Float32)
        indices = cute.make_rmem_tensor((self.banks,), Int32)
        for j in cutlass.range_constexpr(self.banks):
            pos = lane + j * 32
            idx = Int32(-1)
            if pos < k:
                idx = packed[base + pos]
            v = Float32(float('-inf'))
            for i in cutlass.range_constexpr(self.items):
                candidate = cute.arch.shuffle_sync(scores[i], idx & 31)
                if idx >= 32 * i:
                    v = candidate
            vals[j], indices[j] = v, idx
        if cutlass.const_expr(self.banks == 1):
            vals[0], indices[0] = self._sort_short(vals[0], indices[0], lane)
        else:
            self._sort_long(vals, indices, lane)
        for j in cutlass.range_constexpr(self.banks):
            pos = lane + j * 32
            # Early repair consumes four winners but ties depend on the
            # full 16-entry radix partition and its 32-lane bitonic sort.
            keep = 4 if cutlass.const_expr(self.repair) else k
            if row < n and pos < keep:
                values[row * keep + pos] = vals[j]
                ids[row * keep + pos] = Int64(indices[j] & 127)


class SelectWide(SelectRows):
    """One CTA per flat row above the packed limit, up to 1,024 columns."""
    def __init__(self, width, short):
        # Wide selection reuses the ordinary short sort, never the four-slot repair.
        super().__init__(width, 32 if short else width, width)
        self.width = width
        self.short = short

    @cute.jit
    def __call__(self, src, values, ids, n: Int32, e: Int32, k: Int32, stream):
        self.kernel(src, values, ids, e, k).launch(
            grid=(n, 1, 1), block=(self.width, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, src, values, ids, e: Int32, k: Int32):
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]
        smem = cutlass.memory.SmemAllocator()
        scratch = smem.allocate_tensor(Uint64, cute.make_layout((self.width,)))
        x = Float32(float('-inf'))
        if tid < e:
            x = src[row * e + tid]
        bits = nvvm.inline_ptx_hl('mov.b32 {$w0}, {$r0};', write_only_types=[Uint32], read_only_args=[x])
        key = (~bits) if (bits >> Uint32(31)) != 0 else bits ^ Uint32(0x80000000)
        if cutlass.const_expr(not self.short):
            # Long lists sort equal numeric values stably after the radix gather.
            # Both zeros are in the greater partition iff the cutoff is negative.
            # Otherwise +0 precedes -0, as in the initial radix selection.
            nonnegative = nvvm.inline_ptx_hl(
                '{ .reg .pred p; setp.ge.f32 p, {$r0}, 0f00000000; bar.red.popc.u32 {$w0}, 0, p; }',
                write_only_types=[Int32], read_only_args=[x])
            if nonnegative < k and bits == Uint32(0x80000000):
                key = Uint32(0x80000000)
        pair = (Uint64(key) << Uint64(10)) | Uint64(1023 - tid)
        if tid >= e:
            pair = Uint64(0)
        pos = tid % 32 if cutlass.const_expr(self.short) else tid
        for level in cutlass.range_constexpr(5 if self.short else self.levels):
            for j in cutlass.range_constexpr(level + 1):
                offset = 1 << (level - j)
                if cutlass.const_expr(offset < 32):
                    peer = cute.arch.shuffle_sync_bfly(pair, offset)
                else:
                    scratch[tid] = pair
                    cute.arch.sync_threads()
                    peer = scratch[tid ^ offset]
                    cute.arch.sync_threads()
                high = ((pos & (2 << level)) == 0) == ((pos & offset) == 0)
                if (pair < peer) == high:
                    pair = peer
        if cutlass.const_expr(self.short):
            # Each warp already owns a descending list. Pair it with the
            # reversed list of a retiring warp, retaining the larger half.
            # Disjoint scratch ranges need just one barrier per merge.
            for level in cutlass.range_constexpr(self.levels - 5):
                half = self.width >> (level + 1)
                if tid >= half and tid < 2 * half:
                    scratch[tid] = pair
                cute.arch.sync_threads()
                if tid < half:
                    peer = scratch[(tid ^ 31) + half]
                    if pair < peer:
                        pair = peer
                    for j in cutlass.range_constexpr(5):
                        offset = 16 >> j
                        peer = cute.arch.shuffle_sync_bfly(pair, offset)
                        if (pair < peer) == ((tid & offset) == 0):
                            pair = peer
        idx = 1023 - Int32(pair & Uint64(1023))
        v = Float32(float('-inf'))
        if cutlass.const_expr(self.short):
            if tid < 32:
                # Restore gather order before ATen's tie-sensitive short sort.
                cutoff = cute.arch.shuffle_sync(Uint32(pair >> Uint64(10)), k - 1)
                order = idx if Uint32(pair >> Uint64(10)) > cutoff else idx + 1024
                if tid >= k:
                    order = Int32(2048)
                for level in cutlass.range_constexpr(5):
                    for j in cutlass.range_constexpr(level + 1):
                        distance = 1 << (level - j)
                        other = cute.arch.shuffle_sync_bfly(order, distance)
                        low = ((tid & (2 << level)) == 0) == ((tid & distance) == 0)
                        order = min(order, other) if low else max(order, other)
                idx = Int32(-1)
                if tid < k:
                    idx = order & 1023
                    v = src[row * e + idx]
                v, idx = self._sort_short(v, idx, tid)
        else:
            if tid < k:
                v = src[row * e + idx]
        if tid < k:
            values[row * k + tid] = v
            ids[row * k + tid] = Int64(idx)


@lru_cache(maxsize=24)
def _compile_banks(width, slots, threads, repair=False, pool_rows=0, segmented=False):
    def tensor(dtype):
        return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(),), stride=(1,),
                                             assumed_align=4 if dtype == Float32 else 8)
    kernel = SelectWide(width, slots == 32) if width > 128 else SelectRows(width, slots, threads, repair, pool_rows, segmented)
    src = (tensor(Float32), tensor(Float32), tensor(Int64), tensor(Int64)) if repair else tensor(Float32)
    if segmented:
        src = (*src, tensor(Int64), tensor(Int64), tensor(Int32))
    from ._expert_cache import compile_static
    signature = (
        '_compile_banks', width, slots, threads, repair, pool_rows, segmented,
    )
    return compile_static(signature, kernel, src, tensor(Float32),
                        tensor(Int64), Int32(1), Int32(1), Int32(1),
                        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                        options='--enable-tvm-ffi --opt-level 3')


@lru_cache(maxsize=128)
def compile_select(n, e, k, threads=128):
    if not (0 < n and 1 <= k <= e <= 1024 and n * e < 2**31
            and threads in (64, 128, 256)):
        raise ValueError('Expected FP32 routing rows with 1<=K<=E<=1024')
    width = max(32, 1 << (e - 1).bit_length())
    fn = (_compile_banks(width, 32 if k <= 32 else width, width) if width > 128 else
          _compile_banks(width, max(32, 1 << (k - 1).bit_length()), threads))

    def launch(src, values, ids):
        fn(src, values, ids, n, e, k)
    return launch


@lru_cache(maxsize=16)
def compile_repair_four(pool_rows=0, segmented=False, width=64):
    if width not in (32, 64, 128):
        raise ValueError("Expected one, two or four warp stripes")
    return _compile_banks(width, 32, 128, True, pool_rows, segmented)
