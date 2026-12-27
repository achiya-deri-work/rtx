"""CuTe radix order statistics and packed, stable per-expert quota selection.

No CUB, NVCC or CUDA C++ dependency. All hard decisions are nondifferentiable.
"""
from functools import lru_cache
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32,Int32,Int64,Uint32,Uint64,Boolean
from cutlass.experimental.primitives import nvvm_wrapper as nvvm


@cute.jit
def ordered_float(value:Float32):
    value=Float32(0) if value==Float32(0) else value
    bits=nvvm.inline_ptx_hl('mov.b32 {$w0}, {$r0};',write_only_types=[Uint32],read_only_args=[value])
    result=bits^Uint32(0x80000000)
    if (bits&Uint32(0x80000000))!=0:result=~bits
    if value!=value:result=Uint32(0xffffffff)
    return result


@cute.jit
def unordered_float(key:Uint32):
    bits=~key
    if (key&Uint32(0x80000000))!=0:bits=key^Uint32(0x80000000)
    return nvvm.inline_ptx_hl('mov.b32 {$w0}, {$r0};',write_only_types=[Float32],read_only_args=[bits])


@cute.jit
def histogram_add(hist,digit,tidx):
    # One shared atomic per equal-digit warp group, including uniform inputs.
    peers=nvvm.inline_ptx_hl('match.any.sync.b32 {$w0}, {$r0}, 0xffffffff;',
                             write_only_types=[Uint32],read_only_args=[Uint32(digit)])
    previous=(Uint32(1)<<Uint32(tidx%32))-Uint32(1)
    if digit<16 and cute.arch.popc(peers&previous)==0:
        cute.arch.atomic_add(hist.iterator+digit,Int32(cute.arch.popc(peers)))


@cute.jit
def update_radix(hist,prefix,rank,tidx,shift):
    cute.arch.sync_threads()
    if tidx==0:
        remaining=rank[0]
        chosen=Int32(0)
        active=Boolean(True)
        for i in cutlass.range_constexpr(16):
            digit=15-i
            if active:
                count=hist[digit]
                if remaining>=count:remaining-=count
                else:
                    chosen=Int32(digit)
                    active=Boolean(False)
        rank[0]=remaining
        prefix[0]=prefix[0]|(Uint64(chosen)<<Uint64(shift))
    cute.arch.sync_threads()


@cute.jit
def parallel_radix(hist, prefix, rank, tid, shift, done=None):
    """Scan the sixteen bins in descending order. Exactly one lane wins."""
    cute.arch.sync_threads()
    if tid < 32:
        count = Int32(0)
        if tid < 16:
            count = hist[15 - tid]
        end = count
        target = rank[0]
        old = prefix[0]
        for level in cutlass.range_constexpr(4):
            previous = cute.arch.shuffle_sync_up(end, 1 << level)
            if tid >= (1 << level):
                end += previous
        # All lanes must finish reading the old rank and prefix before
        # the selected lane overwrites those shared values.
        cute.arch.sync_warp()
        if tid < 16 and end - count <= target and target < end:
            rank[0] = target - (end - count)
            prefix[0] = old | (Uint64(15 - tid) << Uint64(shift))
            # This lane already has the winning population in a register.
            # The existing CTA barrier publishes all three fields together.
            if cutlass.const_expr(done is not None):
                if count == 1:
                    done[0] = Int32(1)
    cute.arch.sync_threads()


class QuantileKernel:
    def __init__(self,n,e,rank,threads,column,parallel=False,direct=False):
        self.parallel=parallel
        self.direct=direct
        self.n,self.e,self.rank,self.threads,self.column=n,e,rank,threads,column
        self.length=n if column else e
        self.vectors=e if column else n
        self.items=math.ceil(self.length/threads)
        self.cached=self.items<=64

    @cute.jit
    def __call__(self,src,dst,stream:cuda.CUstream):
        self.kernel(src,dst).launch(grid=(self.vectors,1,1),block=(self.threads,1,1),stream=stream)

    @cute.jit
    def key(self,src,vector,element):
        key=Uint64(0)
        if element<self.length:
            index=element*self.e+vector if self.column else vector*self.e+element
            key=Uint64(ordered_float(src[index]))
        return key

    @cute.kernel
    def kernel(self,src,dst):
        tidx,_,_=cute.arch.thread_idx()
        vector,_,_=cute.arch.block_idx()
        smem=cutlass.memory.SmemAllocator()
        hist=smem.allocate_tensor(Int32,cute.make_layout((16,)))
        prefix=smem.allocate_tensor(Uint64,cute.make_layout((1,)))
        rank=smem.allocate_tensor(Int32,cute.make_layout((1,)))
        if tidx==0:prefix[0]=Uint64(0);rank[0]=Int32(self.rank)
        if cutlass.const_expr(self.cached):
            keys=cute.make_rmem_tensor((self.items,),Uint64)
            for j in cutlass.range_constexpr(self.items):keys[j]=self.key(src,vector,tidx+j*self.threads)
        cute.arch.sync_threads()
        for step in cutlass.range(0,8,unroll=1):
            if tidx<16:hist[tidx]=Int32(0)
            cute.arch.sync_threads()
            shift=28-step*4
            mask=Uint64(0xffffffff)^((Uint64(1)<<Uint64(shift+4))-Uint64(1))
            wanted=prefix[0]
            if cutlass.const_expr(self.cached):
                for j in cutlass.range_constexpr(self.items):
                    key=keys[j]
                    digit=Int32(16)
                    if tidx+j*self.threads<self.length and (key&mask)==wanted:
                        digit=Int32((key>>Uint64(shift))&Uint64(15))
                    if cutlass.const_expr(self.direct):
                        if digit<16:cute.arch.atomic_add(hist.iterator+digit,Int32(1))
                    else:
                        histogram_add(hist,digit,tidx)
            else:
                for j in cutlass.range(0,self.items,unroll=1):
                    key=self.key(src,vector,tidx+j*self.threads)
                    digit=Int32(16)
                    if tidx+j*self.threads<self.length and (key&mask)==wanted:
                        digit=Int32((key>>Uint64(shift))&Uint64(15))
                    histogram_add(hist,digit,tidx)
            if cutlass.const_expr(self.parallel):
                parallel_radix(hist,prefix,rank,tidx,shift)
            else:
                update_radix(hist,prefix,rank,tidx,shift)
        if tidx==0:dst[vector]=unordered_float(Uint32(prefix[0]))


class ByteQuantileKernel(QuantileKernel):
    """Four byte passes with a per-lane cache of ordered FP32 keys."""

    def __init__(self, *args, pools=1):
        super().__init__(*args)
        self.vectors *= pools

    @cute.kernel
    def kernel(self, src, dst):
        tid = cute.arch.thread_idx()[0]
        vector = cute.arch.block_idx()[0]
        expert = vector
        base = Int32(0)
        if cutlass.const_expr(self.vectors != self.e):
            expert = vector % self.e
            base = (vector // self.e) * self.n
        self.select(src, dst, vector, base, expert, Int32(self.n), Int32(self.rank), tid, self.threads, self.items)

    @cute.jit
    def select(self, src, dst, vector, base, expert, length, target_rank, tid, threads: cutlass.Constexpr, items: cutlass.Constexpr):
        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout((256,)))
        prefix = smem.allocate_tensor(Uint32, cute.make_layout((1,)))
        rank = smem.allocate_tensor(Int32, cute.make_layout((1,)))
        if tid == 0:
            rank[0] = target_rank
            prefix[0] = Uint32(0)
        # At 64K rows, 64 keys per lane would alone consume the block's
        # register budget. Split larger tiles between registers and shared memory. The same lane
        # writes and reads each value, with contiguous addresses per warp.
        resident = cutlass.const_expr(40 if items > 50 else items)
        keys = cute.make_rmem_tensor((resident,), Uint32)
        if cutlass.const_expr(items > resident):
            tail = smem.allocate_tensor(Uint32, cute.make_layout(((items - resident) * threads,)))
        for i in cutlass.range_constexpr(items):
            row = tid + i * threads
            key = Uint32(0)
            if row < length:
                key = ordered_float(src[(base + row) * self.e + expert])
            if cutlass.const_expr(i < resident):
                keys[i] = key
            else:
                tail[(i - resident) * threads + tid] = key
        for step in cutlass.range(0, 4, unroll=1):
            if tid < 256:
                hist[tid] = Int32(0)
            cute.arch.sync_threads()
            shift = 24 - step * 8
            mask = Uint32(0)
            if step > 0:
                mask = Uint32(0xffffffff) << Uint32(shift + 8)
            wanted = prefix[0]
            for i in cutlass.range_constexpr(items):
                if cutlass.const_expr(i < resident):
                    key = keys[i]
                else:
                    key = tail[(i - resident) * threads + tid]
                if (key & mask) == wanted and tid + i * threads < length:
                    digit = Int32((key >> Uint32(shift)) & Uint32(255))
                    cute.arch.atomic_add(hist.iterator + digit, Int32(1))
            cute.arch.sync_threads()
            if tid < 32:
                # Each lane owns eight descending buckets. Locate the target
                # in the warp scan, then refine its rank within that lane.
                counts = cute.make_rmem_tensor((8,), Int32)
                end = Int32(0)
                for i in cutlass.range_constexpr(8):
                    counts[i] = hist[255 - tid * 8 - i]
                    end += counts[i]
                total = end
                target = rank[0]
                old = prefix[0]
                for level in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_up(end, 1 << level)
                    if tid >= 1 << level:
                        end += other
                cute.arch.sync_warp()
                left = end - total
                for i in cutlass.range_constexpr(8):
                    if left <= target and target < left + counts[i]:
                        rank[0] = target - left
                        prefix[0] = old | (Uint32(255 - tid * 8 - i) << Uint32(shift))
                    left += counts[i]
            cute.arch.sync_threads()
        if tid == 0:
            dst[vector] = unordered_float(prefix[0])


class SegmentedByteQuantile(ByteQuantileKernel):
    """Use small CTAs for short pools and one large CTA per long column.

    Each long pool owns exactly one grid point, the first multiple of
    short_rows in its half-open interval. Its pool index is already available
    in the row map. Empty and inactive intervals never participate.
    """
    short_rows = 3072

    @cute.jit
    def __call__(self, args, dst, stream: cuda.CUstream):
        src, cu, sequence = args
        self.small(src, cu, dst).launch(
            grid=(self.vectors, 1, 1), block=(256, 1, 1), stream=stream)
        self.large(src, cu, sequence, dst).launch(
            grid=(cute.ceil_div(self.n, self.short_rows)*self.e, 1, 1),
            block=(1024, 1, 1), stream=stream)

    @cute.kernel
    def small(self, src, cu, dst):
        tid = cute.arch.thread_idx()[0]
        vector = cute.arch.block_idx()[0]
        pool = vector // self.e
        base = cu[pool]
        length = cu[pool + 1] - base
        if length > 0 and length <= self.short_rows:
            self.select(src, dst, vector, base, vector % self.e, length,
                        length * self.rank // self.e, tid, 256, self.short_rows // 256)
        elif length == 0 and tid == 0:
            dst[vector] = Float32(0)

    @cute.kernel
    def large(self, src, cu, sequence, dst):
        tid = cute.arch.thread_idx()[0]
        block = cute.arch.block_idx()[0]
        anchor = (block // self.e) * self.short_rows
        expert = block % self.e
        pool = Int32(sequence[anchor])
        base = cu[pool]
        end = cu[pool+1]
        length = end - base
        if length > self.short_rows and anchor < end and anchor - self.short_rows < base:
            self.select(src, dst, pool*self.e+expert, base, expert, length,
                        length * self.rank // self.e, tid, 1024, self.items)


@lru_cache(maxsize=64)
def compile_segmented_byte(n, e, k, pools):
    if not (0 < n <= 32768 and 32 < e <= 64 and 0 < k < e and 0 < pools <= 64):
        raise ValueError("Invalid segmented byte selector geometry")
    def fake(dtype, length):
        return cute.runtime.make_fake_tensor(dtype,(length,),stride=(1,),assumed_align=4)
    kernel = SegmentedByteQuantile(n, e, k, 1024, True, True, True, pools=pools)
    return cute.compile(kernel, (fake(Float32, n*e), fake(Int32, pools+1), fake(Int64, n)),
                        fake(Float32, pools*e), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                        options='--enable-tvm-ffi --opt-level 3')


@lru_cache(maxsize=128)
def compile_quantile(n,e,rank,threads,column,parallel=False,direct=False,pools=1):
    from ..routing import _byte_columns, _flat_byte_columns
    src=cute.runtime.make_fake_tensor(Float32,(pools*n*e,),stride=(1,),assumed_align=16)
    dst=cute.runtime.make_fake_tensor(Float32,(pools*e if column else n,),stride=(1,),assumed_align=4)
    wide = column and parallel and direct and threads == 1024
    use_bytes = _flat_byte_columns(n,e) if pools == 1 else _byte_columns(n,e)
    if wide and use_bytes:
        # Multiple pools add independent column CTAs. Use half blocks when
        # this still leaves at most sixteen keys per lane.
        if pools > 1 and n <= 8192:
            threads = 512
        kernel=ByteQuantileKernel(n,e,rank,threads,column,parallel,direct,pools=pools)
    else:
        if pools!=1:raise ValueError('Multiple pools require the byte selector')
        kernel=QuantileKernel(n,e,rank,threads,column,parallel,direct)
    from ._expert_cache import compile_static
    signature = (
        'compile_quantile', n, e, rank, threads, column, parallel, direct, pools,
    )
    return compile_static(signature, kernel,src,dst,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options='--enable-tvm-ffi --opt-level 3')


class WarpQuantileKernel:
    """Exact row order statistic, one warp/row and no CTA-wide barriers.

    Sorting operates on the same ordered FP32 keys as radix selection. Padding
    keys are below every valid ordered value; descending rank is unchanged.
    """
    def __init__(self,n,e,rank,threads,pool_rows=0,pools=0,expert_major=False):
        self.expert_major=expert_major
        self.pools=pools
        self.pool_rows=pool_rows
        if n<1 or not 1<=e<=128 or not 0<=rank<e or threads not in (64,128,256):
            raise ValueError('Warp quantile requires N>0, E=1..128, a valid rank and 64/128/256 threads')
        self.n,self.e,self.rank,self.threads=n,e,rank,threads
        self.width=max(32,1<<(e-1).bit_length())
        self.items=self.width//32
        self.levels=self.width.bit_length()-1

    @cute.jit
    def __call__(self,src,dst,stream:cuda.CUstream):
        self.kernel(src,dst).launch(grid=(cute.ceil_div(self.n,self.threads//32),1,1),
                                    block=(self.threads,1,1),stream=stream)

    @cute.kernel
    def kernel(self,src,dst):
        tidx,_,_=cute.arch.thread_idx()
        block,_,_=cute.arch.block_idx()
        lane=tidx%32
        row=block*(self.threads//32)+tidx//32
        keys=cute.make_rmem_tensor((self.items,),Uint32)
        updated=cute.make_rmem_tensor((self.items,),Uint32)
        if cutlass.const_expr(self.pool_rows>0 or self.pools>0):
            pool=Int32(0)
            if cutlass.const_expr(self.pools>0):
                matrix,prices,sequence=src
                if row<self.n:pool=Int32(sequence[row])
            else:
                matrix,prices=src
                pool=row//self.pool_rows
            values=cute.make_rmem_tensor((self.items,),Float32)
            values.fill(Float32(0))
        for item in cutlass.range_constexpr(self.items):
            column=lane+item*32
            key=Uint32(0)
            if row<self.n and column<self.e:
                if cutlass.const_expr(self.pool_rows>0 or self.pools>0):
                    values[item]=matrix[row*self.e+column]
                    key=ordered_float(values[item]-prices[pool*self.e+column])
                else:key=ordered_float(src[row*self.e+column])
            keys[item]=key
        for level in cutlass.range_constexpr(self.levels):
            width=1<<(level+1)
            for part in cutlass.range_constexpr(level+1):
                distance=1<<(level-part)
                for item in cutlass.range_constexpr(self.items):
                    value=keys[item]
                    if cutlass.const_expr(distance<32):
                        peer=cute.arch.shuffle_sync_bfly(value,distance)
                    else:
                        peer=keys[item^(distance//32)]
                    index=lane+item*32
                    ascending=(index&width)==0
                    lower=(index&distance)==0
                    lo=value if value<peer else peer
                    hi=value if value>peer else peer
                    updated[item]=lo if ascending==lower else hi
                # Register-bank distances must read the old bank throughout
                # each comparator layer, not a partner already overwritten.
                for item in cutlass.range_constexpr(self.items):keys[item]=updated[item]
        target=self.width-1-self.rank
        if cutlass.const_expr(self.pool_rows>0 or self.pools>0):
            cutoff=cute.arch.shuffle_sync(unordered_float(keys[target//32]),target%32)
            if cutlass.const_expr(self.expert_major):
                # Row-owning warps write a padded tile, then contiguous
                # groups of lanes store consecutive rows of one expert.
                warps=self.threads//32
                pitch=self.width+1
                smem=cutlass.memory.SmemAllocator()
                tile=smem.allocate_tensor(Float32,cute.make_layout(warps*pitch))
                for item in cutlass.range_constexpr(self.items):
                    tile[(tidx//32)*pitch+lane+item*32]=values[item]-cutoff
                cute.arch.sync_threads()
                for item in cutlass.range_constexpr(self.items):
                    pos=tidx+item*self.threads
                    col=pos//warps
                    r=pos%warps
                    token=block*warps+r
                    if col<self.e and token<self.n:
                        if cutlass.const_expr(self.pool_rows == self.n):
                            dst[col*self.n+token]=tile[r*pitch+col]
                        else:
                            pool_base=(token//self.pool_rows)*self.pool_rows
                            dst[pool_base*self.e+col*self.pool_rows+token-pool_base]=tile[r*pitch+col]
            else:
                for item in cutlass.range_constexpr(self.items):
                    column=lane+item*32
                    if row<self.n and column<self.e:
                        dst[row*self.e+column]=values[item]-cutoff
        else:
            if row<self.n and lane==target%32:
                dst[row]=unordered_float(keys[target//32])


@lru_cache(maxsize=128)
def compile_warp_quantile(n,e,rank,threads,pool_rows=0,pools=0):
    src=cute.runtime.make_fake_tensor(Float32,(n*e,),stride=(1,),assumed_align=4)
    dst=cute.runtime.make_fake_tensor(Float32,(n*e if pool_rows or pools else n,),stride=(1,),assumed_align=4)
    if pool_rows:
        src=(src,cute.runtime.make_fake_tensor(Float32,(n//pool_rows*e,),stride=(1,),assumed_align=4))
    elif pools:
        src=(src,cute.runtime.make_fake_tensor(Float32,(pools*e,),stride=(1,),assumed_align=4),
             cute.runtime.make_fake_tensor(Int64,(n,),stride=(1,),assumed_align=8))
    from ._expert_cache import compile_static
    signature = (
        'compile_warp_quantile', n, e, rank, threads, pool_rows, pools,
    )
    return compile_static(signature, WarpQuantileKernel(n,e,rank,threads,pool_rows,pools),src,dst,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options='--enable-tvm-ffi --opt-level 3')


class FusedPrices:
    """One flat QB round. The scratch between the two launches is [E,N]."""
    def __init__(self,n,e,k,threads):
        self.rows=WarpQuantileKernel(n,e,k,threads,pool_rows=n,expert_major=True)
        # One contiguous single-column pool per expert.
        self.columns=ByteQuantileKernel(n,1,n*k//e,1024,True,True,True,pools=e)

    @cute.jit
    def __call__(self,values,prices,scratch,out,stream:cuda.CUstream):
        self.rows((values,prices),scratch,stream)
        self.columns(scratch,out,stream)


@lru_cache(maxsize=128)
def compile_fused_prices(n,e,k,threads):
    from ..routing import _fused_columns
    from ._expert_cache import compile_static
    if not _fused_columns(n,e) or not 0<k<e or n*k%e:
        raise ValueError('Invalid flat fused QB geometry')
    def tensor(count):
        return cute.runtime.make_fake_tensor(Float32,(count,),stride=(1,),assumed_align=4)
    return compile_static(('compile_fused_prices',n,e,k,threads),FusedPrices(n,e,k,threads),
        tensor(n*e),tensor(e),tensor(n*e),tensor(e),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options='--enable-tvm-ffi --opt-level 3')


class QuotaKernel:
    def __init__(self,m,e,k,threads,mode,target=False,stride=0):
        self.stride=stride
        self.m,self.e,self.k,self.threads=m,e,k,threads
        self.mode,self.target=mode,target

    @cute.jit
    def __call__(self,sources,targets,gains,surplus,deficit,slots,loads,phase,
                 counts,offsets,keys,thresholds,source_mask,target_mask,result,new_loads,new_phase,
                 stream:cuda.CUstream):
        blocks=cute.ceil_div(self.m,self.threads)
        if cutlass.const_expr(self.mode=='init'):blocks=cute.ceil_div(self.e,self.threads)
        if cutlass.const_expr(self.mode=='prefix'):blocks=1
        if cutlass.const_expr(self.mode=='select'):blocks=self.e
        if cutlass.const_expr(self.mode=='mark' and not self.target):
            blocks=cute.ceil_div(max(self.m,self.e),self.threads)
        self.kernel(sources,targets,gains,surplus,deficit,slots,loads,phase,counts,offsets,keys,
                    thresholds,source_mask,target_mask,result,new_loads,new_phase).launch(
            grid=(blocks,1,1),block=(self.threads,1,1),stream=stream)

    @cute.jit
    def active(self,groups,gains,quotas,source_mask,index):
        active=Boolean(False)
        if index<self.m:
            group=groups[index]
            if group>=0 and group<self.e:
                active=quotas[group]>0 and gains[index]!=Float32(float('-inf'))
                if cutlass.const_expr(self.target):active=active and source_mask[index]
        return active

    @cute.jit
    def key(self,gains,index):
        return (Uint64(ordered_float(gains[index]))<<Uint64(32))|Uint64(Uint32(0xffffffff)-Uint32(index))

    @cute.kernel
    def kernel(self,sources,targets,gains,surplus,deficit,slots,loads,phase,
               counts,offsets,keys,thresholds,source_mask,target_mask,result,new_loads,new_phase):
        tidx,_,_=cute.arch.thread_idx()
        block,_,_=cute.arch.block_idx()
        index=block*self.threads+tidx
        groups=targets if self.target else sources
        quotas=deficit if self.target else surplus
        if cutlass.const_expr(self.mode=='init'):
            if index<self.e:counts[index]=Int32(0);new_loads[index]=loads[index]
            if index==0:
                new_phase[0]=phase[0]+Int64(1)
                if cutlass.const_expr(self.stride>0):
                    offsets[0]=Int32(0)
                    offsets[1]=Int32(0)
        elif cutlass.const_expr(self.mode in ('group_count','group_scatter')):
            if cutlass.const_expr(self.stride > 0 and self.mode == 'group_scatter'):
                # Seed every original slot, including ineligible proposals.
                # The final pass only visits accepted target keys.
                if index < self.m:
                    result[(index // self.k) * self.k + slots[index]] = sources[index]
            # All lanes, including a partial final warp, participate. The
            # inactive group never reserves positions. Each other leader
            # reserves a contiguous interval, ordered by lane within a warp.
            group=Int32(-1)
            if self.active(groups,gains,quotas,source_mask,index):
                group=Int32(groups[index])
            peers=nvvm.inline_ptx_hl('match.any.sync.b32 {$w0}, {$r0}, 0xffffffff;',
                write_only_types=[Uint32],read_only_args=[Uint32(group)])
            lane=tidx%32
            previous=(Uint32(1)<<Uint32(lane))-Uint32(1)
            rank=Int32(cute.arch.popc(peers&previous))
            pos=Int32(0)
            if rank==0 and group>=0:
                pos=cute.arch.atomic_add(counts.iterator+group,Int32(cute.arch.popc(peers)))
            if cutlass.const_expr(self.mode=='group_scatter'):
                first=nvvm.inline_ptx_hl('bfind.u32 {$w0}, {$r0};',
                    write_only_types=[Uint32],read_only_args=[peers&(~peers+Uint32(1))])
                pos=cute.arch.shuffle_sync(pos,Int32(first))
                if group>=0:
                    if cutlass.const_expr(self.stride>0):
                        if pos+rank<self.stride:
                            keys[group*self.stride+pos+rank]=self.key(gains,index)
                    else:
                        keys[offsets[group]+pos+rank]=self.key(gains,index)
        elif cutlass.const_expr(self.mode=='count'):
            if self.active(groups,gains,quotas,source_mask,index):
                cute.arch.atomic_add(counts.iterator+groups[index],Int32(1))
        elif cutlass.const_expr(self.mode=='prefix'):
            smem=cutlass.memory.SmemAllocator()
            scratch=smem.allocate_tensor(Int32,cute.make_layout((self.threads//32+1,)))
            if tidx==0:scratch[self.threads//32]=Int32(0)
            cute.arch.sync_threads()
            for tile in cutlass.range(0,cute.ceil_div(self.e,self.threads),unroll=1):
                i=tile*self.threads+tidx
                value=Int32(0)
                if i<self.e:value=counts[i]
                total=value
                for level in cutlass.range_constexpr(5):
                    previous=cute.arch.shuffle_sync_up(total,1<<level)
                    if tidx%32>=1<<level:total+=previous
                if tidx%32==31:scratch[tidx//32]=total
                cute.arch.sync_threads()
                for warp in cutlass.range_constexpr(self.threads//32):
                    if tidx//32>warp:total+=scratch[warp]
                total+=scratch[self.threads//32]
                if i<self.e:offsets[i]=total-value;counts[i]=Int32(0)
                cute.arch.sync_threads()
                if tidx==self.threads-1:scratch[self.threads//32]=total
                cute.arch.sync_threads()
            if tidx==0:offsets[self.e]=scratch[self.threads//32]
        elif cutlass.const_expr(self.mode=='scatter'):
            if self.active(groups,gains,quotas,source_mask,index):
                group=groups[index]
                position=cute.arch.atomic_add(counts.iterator+group,Int32(1))
                keys[offsets[group]+position]=self.key(gains,index)
        elif cutlass.const_expr(self.mode=='select'):
            count=offsets[block+1]-offsets[block]
            take=Int32(quotas[block])
            if count>take and take>0:
                smem=cutlass.memory.SmemAllocator()
                hist=smem.allocate_tensor(Int32,cute.make_layout((16,)))
                prefix=smem.allocate_tensor(Uint64,cute.make_layout((1,)))
                rank=smem.allocate_tensor(Int32,cute.make_layout((1,)))
                if tidx==0:prefix[0]=Uint64(0);rank[0]=take-1
                cute.arch.sync_threads()
                for step in cutlass.range(0,16,unroll=1):
                    if tidx<16:hist[tidx]=Int32(0)
                    cute.arch.sync_threads()
                    shift=60-step*4
                    mask=Uint64(0)
                    if step>0:mask=(~Uint64(0))<<Uint64(shift+4)
                    wanted=prefix[0]
                    for j in cutlass.range(0,cute.ceil_div(count,self.threads),unroll=1):
                        element=tidx+j*self.threads
                        digit=Int32(16)
                        if element<count:
                            key=keys[offsets[block]+element]
                            if (key&mask)==wanted:digit=Int32((key>>Uint64(shift))&Uint64(15))
                        histogram_add(hist,digit,tidx)
                    update_radix(hist,prefix,rank,tidx,shift)
                if tidx==0:thresholds[block]=prefix[0]
            else:
                if tidx==0:thresholds[block]=Uint64(0)
        elif cutlass.const_expr(self.mode in ('mark','mark_count','mark_apply')):
            # Source packing used counts as per-expert cursors. Target
            # counting must start from zero, even when the source and target
            # quota sets are disjoint: stale counts shift target offsets and
            # can exceed the M-key workspace under severe valid imbalance.
            # For mark_count, source selection already reset every counter
            # in a separate launch. Resetting here would race other CTAs.
            if cutlass.const_expr(not self.target and self.mode=='mark'):
                if index<self.e:counts[index]=Int32(0)
            if index<self.m:
                accept=Boolean(False)
                if self.active(groups,gains,quotas,source_mask,index):
                    gain=gains[index]
                    accept=(self.key(gains,index)>=thresholds[groups[index]] and gain==gain
                            and gain!=Float32(float('inf')) and gain!=Float32(float('-inf')))
                if cutlass.const_expr(self.mode=='mark_count'):
                    source_mask[index]=accept
                    if accept:
                        dst=targets[index]
                        if dst>=0 and dst<self.e:
                            if deficit[dst]>0:
                                pos=cute.arch.atomic_add(counts.iterator+dst,Int32(1))
                                if cutlass.const_expr(self.stride>0):
                                    if pos<self.stride:
                                        keys[dst*self.stride+pos]=self.key(gains,index)
                elif cutlass.const_expr(self.mode=='mark_apply'):
                    self.apply(index,accept,slots,targets,sources,result,new_loads)
                elif cutlass.const_expr(self.target):target_mask[index]=accept
                else:source_mask[index]=accept
        elif cutlass.const_expr(self.mode=='direct'):
            if index<self.m:
                accept=Boolean(False)
                if self.active(groups,gains,quotas,source_mask,index):
                    gain=gains[index]
                    if gain==gain and gain!=Float32(float('inf')) and gain!=Float32(float('-inf')):
                        group=groups[index]
                        key=self.key(gains,index)
                        remaining=Int32(quotas[group])
                        j=Int32(0)
                        while j<self.m and remaining>0:
                            if groups[j]==group:
                                if self.active(groups,gains,quotas,source_mask,j):
                                    if self.key(gains,j)>key:remaining-=1
                            j+=1
                        accept=remaining>0
                if cutlass.const_expr(self.target):target_mask[index]=accept
                else:source_mask[index]=accept
        else:
            if index<self.m:
                accepted=target_mask[index]
                self.apply(index,accepted,slots,targets,sources,result,new_loads)

    @cute.jit
    def apply(self,index,accepted,slots,targets,sources,result,new_loads):
        result[(index//self.k)*self.k+slots[index]]=targets[index] if accepted else sources[index]
        if accepted:
            cute.arch.atomic_add(new_loads.iterator+sources[index],Int64(-1))
            cute.arch.atomic_add(new_loads.iterator+targets[index],Int64(1))


def compile_quota_kernels(m,e,kernels,*,key_count=None):
    """Compile only the selected passes against the shared scratch ABI."""
    def fake(dtype,size):return cute.runtime.make_fake_tensor(dtype,(size,),stride=(1,),assumed_align=8 if dtype in (Int64,Uint64) else 4 if dtype!=Boolean else 1)
    tensors=[fake(Int64,m),fake(Int64,m),fake(Float32,m),fake(Int64,e),fake(Int64,e),
             fake(Int64,m),fake(Int64,e),fake(Int64,1),fake(Int32,e),fake(Int32,e+1),
             fake(Uint64,key_count or m),fake(Uint64,e),fake(Boolean,m),fake(Boolean,m),fake(Int64,m),
             fake(Int64,e),fake(Int64,1)]
    stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    from ._expert_cache import compile_static
    # QuotaKernel and CachedQuotaSelect share the tensor ABI. Kernel type,
    # pass, direction and workspace layout all specialize the generated code.
    def compile_pass(kernel):
        signature = ('quota', m, e, key_count, type(kernel).__module__,
                     type(kernel).__qualname__, tuple(sorted(vars(kernel).items())))
        return compile_static(signature, kernel, *tensors, stream,
                              options='--enable-tvm-ffi --opt-level 3')
    return tuple(compile_pass(kernel) for kernel in kernels)


@lru_cache(maxsize=128)
def compile_quota(m,e,k,threads=128,segmented=True):
    stages=[('init',False)]
    for target in (False,True):
        stages.extend((mode,target) for mode in (('count','prefix','scatter','select','mark') if segmented else ('direct',)))
    stages.append(('apply',True))
    return compile_quota_kernels(m,e,(QuotaKernel(m,e,k,threads,mode,target) for mode,target in stages))


@cute.extern(name='cudaGraphSetConditional',inline=False)
def set_graph_condition(handle:Uint64,value:Uint32)->None:
    ...


class ConditionKernel:
    def __init__(self,e,capacity,rounds,upper=None):
        self.e,self.capacity,self.rounds=e,capacity,rounds
        self.upper=capacity if upper is None else upper

    @cute.jit
    def __call__(self,loads,phase,handle:Uint64,stream:cuda.CUstream):
        self.kernel(loads,phase,handle).launch(grid=(1,1,1),block=(128,1,1),stream=stream)

    @cute.kernel
    def kernel(self,loads,phase,handle:Uint64):
        tidx,_,_=cute.arch.thread_idx()
        smem=cutlass.memory.SmemAllocator()
        scratch=smem.allocate_tensor(Int32,cute.make_layout((4,)))
        unfinished=Int32(0)
        for i in cutlass.range(tidx,self.e,128,unroll=1):
            if loads[i]<self.capacity or loads[i]>self.upper:unfinished=Int32(1)
        any_warp=cute.arch.vote_any_sync(unfinished!=0)
        if tidx%32==0:scratch[tidx//32]=Int32(any_warp)
        cute.arch.sync_threads()
        if tidx==0:
            flag=Int32(0)
            for i in cutlass.range_constexpr(4):flag=flag|scratch[i]
            set_graph_condition(handle,Uint32(flag!=0 and phase[0]<self.rounds))


@lru_cache(maxsize=64)
def compile_condition(e,capacity,rounds,upper=None):
    def fake(size):return cute.runtime.make_fake_tensor(Int64,(size,),stride=(1,),assumed_align=8)
    from ._expert_cache import compile_static
    signature = (
        'compile_condition', e, capacity, rounds, upper,
    )
    return compile_static(signature, ConditionKernel(e,capacity,rounds,upper),fake(e),fake(1),Uint64(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options='--enable-tvm-ffi --opt-level 3')
