"""CuTe assignment histograms for an exact, static 32-expert pool."""

from functools import lru_cache

import cutlass
from cutlass import Int32, Int64, Uint32, cute

from ._expert_cache import compile_static
from .routing_metadata import _fake


class CountAssignments:
    """Each CTA owns a contiguous slice, or all assignments for one expert."""

    def __init__(self, size, threads, items):
        self.size = size
        self.threads = threads
        self.items = items
        self.grid = size // (threads * items) if items else 32

    @cute.jit
    def __call__(self, ids, out, stream):
        self.kernel(ids, out).launch(
            grid=(self.grid, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ids, out):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        mem = cutlass.memory.SmemAllocator()
        if cutlass.const_expr(self.items > 0):
            hist = mem.allocate_tensor(Int32, cute.make_layout((32,)))
            if t < 32:
                hist[t] = Int32(0)
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(self.items):
                slot = (b * self.items + i) * self.threads + t
                value = ids[slot]
                # Out-of-range IDs must fail the caller's capacity check.
                if (value >= 0) & (value < 32):
                    cute.arch.atomic_add(hist.iterator + Int32(value), Int32(1))
            cute.arch.sync_threads()
            if t < 32:
                cute.arch.atomic_add(out.iterator + t, Int64(hist[t]))
        else:
            # No inter-CTA communication or initialization of global counts.
            sums = mem.allocate_tensor(Int32, cute.make_layout((self.threads // 32,)))
            total = Int32(0)
            for i in cutlass.range(0, self.size // self.threads, unroll=8):
                mask = Uint32(
                    cute.arch.vote_ballot_sync(ids[i * self.threads + t] == b)
                )
                total += Int32(cute.arch.popc(mask))
            if t % 32 == 0:
                sums[t // 32] = total
            cute.arch.sync_threads()
            if t == 0:
                result = Int32(0)
                for w in cutlass.range_constexpr(self.threads // 32):
                    result += sums[w]
                out[b] = Int64(result)


@lru_cache(maxsize=32)
def compile_counts(size, threads, items):
    if (
        threads not in (128, 256, 512)
        or items not in (0, 1, 2, 4, 8)
        or not 0 < size < 2**31
        or size % (threads * max(1, items))
    ):
        raise ValueError("Expected complete assignment tiles")
    return compile_static(
        ("count_assignments", size, threads, items),
        CountAssignments(size, threads, items),
        _fake(Int64, size),
        _fake(Int64, 32),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )
