"""Static fixed-pool row/column Sinkhorn variants, preserving saved FP32 states."""
import math
from functools import lru_cache

import cutlass
from cutlass import Float32, Int32, cute

from .routing_varlen import ShardedColumnSinkhorn


class FlatColumns(ShardedColumnSinkhorn):
    @cute.jit
    def bounds(self,unused,tidx,block):
        shard=block//self.tiles
        expert=(block%self.tiles)*self.groups+tidx%self.groups
        rows=cute.ceil_div(self.n,self.shards*self.row_threads)*self.row_threads
        a=shard*rows
        z=cutlass.min(Int32(self.n),a+rows)
        return Int32(0),shard,expert,Int32(self.n),a,z


class CachedFlatColumns(FlatColumns):
    """Uniform shards. Split the output pass independently of the FP32 sum tree."""

    def __init__(self, *args):
        super().__init__(*args)
        self.items = self.n // (self.row_threads * self.shards)
        self.stripes = (self.items + 7) // 8

    @cute.jit
    def __call__(self, source, row_shift, column_shift, history, out, scheduled,
                 partial, iteration: Int32, stream):
        blocks = self.tiles * self.shards
        block = (self.threads, 1, 1)
        self.cached(source, row_shift, partial).launch(
            grid=(blocks, 1, 1), block=block, stream=stream)
        self.apply(source, row_shift, column_shift, history, out, scheduled,
                   partial, iteration).launch(
            grid=(blocks * self.stripes, 1, 1), block=block, stream=stream)

    @cute.jit
    def bounds(self, unused, tidx, block):
        # apply() reads all partials. Only the first stripe publishes the shift.
        stripe = block // self.tiles
        expert = (block % self.tiles) * self.groups + tidx % self.groups
        rows = cute.ceil_div(self.n, self.shards * self.stripes)
        a = stripe * rows
        return Int32(0), stripe, expert, Int32(self.n), a, cutlass.min(Int32(self.n), a + rows)

    @cute.kernel
    def cached(self, source, shift, partial):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        shard = block // self.tiles
        col = (block % self.tiles) * self.groups + tid % self.groups
        first = shard * self.items * self.row_threads + tid // self.groups
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.groups * (self.threads // 32),)))
        total = Float32(0)
        if cutlass.const_expr(self.mode == "forward"):
            values = cute.make_rmem_tensor((self.items,), Float32)
            maximum = Float32(float("-inf"))
            if col < self.e:
                for i in cutlass.range_constexpr(self.items):
                    row = first + i * self.row_threads
                    values[i] = source[row * self.e + col] + shift[row]
                    maximum = cute.arch.fmax(maximum, values[i])
            maximum = self.reduce(maximum, scratch, tid, True)
            if col < self.e:
                for i in cutlass.range_constexpr(self.items):
                    total += cute.exp(values[i] - maximum)
            total = self.reduce(total, scratch, tid, False)
            if tid < self.groups and col < self.e:
                partial[shard * self.e + col] = maximum + cute.log(total)
        else:
            if col < self.e:
                for i in cutlass.range_constexpr(self.items):
                    total += source[(first + i * self.row_threads) * self.e + col]
            total = self.reduce(total, scratch, tid, False)
            if tid < self.groups and col < self.e:
                partial[shard * self.e + col] = total


class StripedFlatColumns(CachedFlatColumns):
    """Keep the original shard sums for columns too tall to hold in registers."""

    @cute.kernel
    def cached(self, source, shift, partial):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        shard = block // self.tiles
        col = (block % self.tiles) * self.groups + tid % self.groups
        first = shard * self.items * self.row_threads + tid // self.groups
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.groups * (self.threads // 32),)))
        total = Float32(0)
        # Unroll independent loads, but keep the FP32 additions in row order.
        if cutlass.const_expr(self.mode == "forward"):
            maximum = Float32(float("-inf"))
            for i in cutlass.range(0, self.items, unroll=16):
                row = first + i * self.row_threads
                maximum = cute.arch.fmax(maximum, source[row * self.e + col] + shift[row])
            maximum = self.reduce(maximum, scratch, tid, True)
            for i in cutlass.range(0, self.items, unroll=16):
                row = first + i * self.row_threads
                total += cute.exp(source[row * self.e + col] + shift[row] - maximum)
            total = self.reduce(total, scratch, tid, False)
            if tid < self.groups:
                partial[shard * self.e + col] = maximum + cute.log(total)
        else:
            for i in cutlass.range(0, self.items, unroll=16):
                total += source[(first + i * self.row_threads) * self.e + col]
            total = self.reduce(total, scratch, tid, False)
            if tid < self.groups:
                partial[shard * self.e + col] = total


class FlatRows:
    """Packed warp-row reduction on one static pool; no length or sequence buffers."""
    def __init__(self,n,e,k,threads,mode,pool_rows=0,*,factors=False,pools=0):
        self.factors = factors
        self.pools = pools
        self.columns = (pools or n // pool_rows) * e if factors else 0
        self.pool_rows=pool_rows
        self.n,self.e,self.k,self.threads,self.mode=n,e,k,threads,mode
        self.items=cute.ceil_div(e,32);self.warps=threads//32;self.logmass=math.log(k)

    @cute.jit
    def __call__(self,source,other,shift,history,out,iteration:cutlass.Int32,stream):
        self.kernel(source,other,shift,history,out,iteration,None).launch(
            grid=(cute.ceil_div(self.n,self.warps),1,1),block=(self.threads,1,1),stream=stream)

    @cute.kernel
    def kernel(self,source,other,shift,history,out,iteration:cutlass.Int32,sequence):
        tid,_,_=cute.arch.thread_idx();block,_,_=cute.arch.block_idx()
        lane=tid%32;row=block*self.warps+tid//32
        if row<self.n:
            pool = Int32(0)
            if cutlass.const_expr(self.pools):
                pool = sequence[row]
            elif cutlass.const_expr(self.pool_rows):
                pool = row // self.pool_rows
            values=cute.make_rmem_tensor((self.items,),Float32)
            values.fill(Float32(float('-inf') if self.mode=='forward' else 0))
            maximum=Float32(float('-inf'));total=Float32(0)
            for item in cutlass.range_constexpr(self.items):
                col=lane+item*32
                if col<self.e:
                    value=source[row*self.e+col]
                    if cutlass.const_expr(self.mode=='forward'):
                        value += other[pool * self.e + col]
                    values[item]=value
                if cutlass.const_expr(self.mode=='forward'):maximum=cute.arch.fmax(maximum,values[item])
                else:total+=values[item]
            if cutlass.const_expr(self.mode=='forward'):
                for level in cutlass.range_constexpr(5):
                    maximum=cute.arch.fmax(maximum,cute.arch.shuffle_sync_bfly(maximum,1<<level))
                for item in cutlass.range_constexpr(self.items):total+=cute.exp(values[item]-maximum)
            for level in cutlass.range_constexpr(5):total+=cute.arch.shuffle_sync_bfly(total,1<<level)
            # One FP32 norm and actual rounded shift per row and column.
            # In backward the unused shift argument carries the original scores.
            if cutlass.const_expr(self.factors):
                base = 2 * iteration * (self.n + self.columns)
            else:
                base = 2 * iteration * self.n * self.e
            norm=Float32(0)
            if cutlass.const_expr(self.mode=='forward'):
                norm=maximum+cute.log(total)
                if lane == 0:
                    offset = Float32(self.logmass) - norm
                    shift[row] = offset
                    if cutlass.const_expr(self.factors):
                        history[base + row] = norm
                        history[base + self.n + row] = offset
            elif cutlass.const_expr(self.factors):
                norm = history[base + row]
            for item in cutlass.range_constexpr(self.items):
                col=lane+item*32;idx=row*self.e+col
                if col<self.e:
                    if cutlass.const_expr(self.mode == "forward"):
                        if cutlass.const_expr(not self.factors):
                            history[base + idx] = cute.exp(values[item] - norm)
                    elif cutlass.const_expr(self.factors):
                        prior = Float32(0)
                        if iteration > 0:
                            vector = pool * self.e + col
                            prior = history[base - self.columns + vector]
                        weight = cute.exp((shift[idx] + prior) - norm)
                        out[idx] = values[item] - weight * total
                    else:
                        out[idx] = values[item] - history[base + idx] * total


@lru_cache(maxsize=128)
def compile_flat_rows(n,e,k,steps,threads,mode):
    def f(size):return cute.runtime.make_fake_tensor(Float32,(size,),stride=(1,),assumed_align=16)
    stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    from ._expert_cache import compile_static
    signature = (
        'compile_flat_rows', n, e, k, steps, threads, mode
    )
    return compile_static(signature, FlatRows(n,e,k,threads,mode),f(n*e),f(e if mode=='forward' else 1),
                        f(n if mode=='forward' else 1),f(2*steps*n*e),f(n*e),
                        Int32(0),stream,options='--enable-tvm-ffi --opt-level 3')


@lru_cache(maxsize=128)
def compile_flat_shards(n,e,k,steps,threads,column_groups,shards,mode,cache_rows=False):
    from ..routing import _flat_striped_items

    items = cache_rows and _flat_striped_items(n, e, threads, column_groups, shards)
    cls = FlatColumns
    if items:
        cls = StripedFlatColumns if items > 128 else CachedFlatColumns
    module=cls(n,e,1,k,threads,column_groups,shards,mode)
    def f(size):
        return cute.runtime.make_fake_tensor(Float32,(size,),stride=(1,),assumed_align=16)
    # Existing packed compile ABI; scheduled is unused in our specialized bounds.
    stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    from ._expert_cache import compile_static
    signature = (
        'compile_flat_shards', n, e, k, steps, threads, column_groups, shards, mode,
        cache_rows, cls.__name__
    )
    return compile_static(signature, module,f(n*e),f(n if mode=='forward' else 1),
                        f(e if mode=='forward' else 1),f(2*steps*n*e),
                        f(n*e),f(n if mode=='forward' else 1),f(shards*e),
                        Int32(0),stream,options='--enable-tvm-ffi --opt-level 3')
