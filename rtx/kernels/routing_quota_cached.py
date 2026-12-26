"""Optional register-cached radix thresholds for exact balanced quota repair.

The fused schedule also combines adjacent proposal passes.
Small expert segments load their packed keys once; oversized segments use the
same streaming radix algorithm rather than dropping or truncating proposals.
Optional exact early exit recovers the full selected key once the surviving
prefix contains only one proposal, instead of finishing unused radix digits.
The tradeoff is additional registers even on fallback segments, so cache size
and thread count are execution choices, not a universal default.
"""
from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32,Uint64

from .routing_selection import (QuotaKernel,compile_quota,compile_quota_kernels,
                                histogram_add,parallel_radix,update_radix)


class CachedQuotaSelect(QuotaKernel):
    def __init__(self,m,e,k,threads=128,items=8,target=False,early_exit=False,fused=False,stride=0,combine_stop=False):
        self.stride=stride
        if type(combine_stop) is not bool or (combine_stop and not (early_exit and fused)):
            raise ValueError("Combined stopping requires fused early-exit selection")
        self.combine_stop=combine_stop
        limit = 4096 if fused and early_exit and (threads, items) == (256, 4) else 1024
        if (type(m) is not int or not 0<m<2**31 or type(e) is not int or not 1<=e<=limit
                or type(k) is not int or k<1 or m%k):
            raise ValueError('Cached quota selection requires positive M/K, supported segment count and M<2**31')
        if type(threads) is not int or threads not in (64,128,256):
            raise ValueError('Cached quota selection threads must be 64/128/256')
        if type(items) is not int or items not in (0,4,8,16):
            raise ValueError('Cached quota selection items must be 0/4/8/16')
        if type(target) is not bool:raise TypeError('target must be bool')
        if type(early_exit) is not bool:raise TypeError('early_exit must be bool')
        self.m,self.e,self.k,self.threads=m,e,k,threads
        self.items,self.target=items,target
        self.early_exit=early_exit
        self.fused=fused
        self.capacity=threads*items

    @cute.jit
    def __call__(self,sources,targets,gains,surplus,deficit,slots,loads,phase,
                 counts,offsets,keys,thresholds,source_mask,target_mask,result,new_loads,new_phase,
                 stream:cuda.CUstream):
        self.kernel(sources,targets,gains,surplus,deficit,slots,loads,phase,counts,offsets,keys,
                    thresholds,source_mask,target_mask,result,new_loads,new_phase).launch(
            grid=(self.e,1,1),block=(self.threads,1,1),stream=stream)

    @cute.jit
    def radix_pass(self,keys,cached,base,count,expert,hist,prefix,rank,tidx,step,done=None):
        if tidx<16:hist[tidx]=Int32(0)
        cute.arch.sync_threads()
        shift=60-step*4
        mask=Uint64(0)
        if step>0:mask=(~Uint64(0))<<Uint64(shift+4)
        wanted=prefix[0]
        if count<=self.capacity:
            for item in cutlass.range_constexpr(self.items):
                element=tidx+item*self.threads
                digit=Int32(16)
                key=cached[item]
                if element<count and (key&mask)==wanted:
                    digit=Int32((key>>Uint64(shift))&Uint64(15))
                histogram_add(hist,digit,tidx)
        else:
            for item in cutlass.range(0,cute.ceil_div(count,self.threads),unroll=1):
                element=tidx+item*self.threads
                digit=Int32(16)
                if element<count:
                    key=keys[base+element]
                    if (key&mask)==wanted:digit=Int32((key>>Uint64(shift))&Uint64(15))
                histogram_add(hist,digit,tidx)
        if cutlass.const_expr(self.fused):
            parallel_radix(hist,prefix,rank,tidx,shift,done)
        else:
            update_radix(hist,prefix,rank,tidx,shift)

    @cute.jit
    def recover_unique_key(self,keys,cached,base,count,expert,prefix,thresholds,tidx,shift):
        # The chosen prefix contains exactly one proposal. Its entire key is
        # copied by that one owner; no atomic or approximate threshold is used.
        mask=(~Uint64(0))<<Uint64(shift)
        wanted=prefix[0]
        if count<=self.capacity:
            for item in cutlass.range_constexpr(self.items):
                element=tidx+item*self.threads
                key=cached[item]
                if element<count and (key&mask)==wanted:thresholds[expert]=key
        else:
            for item in cutlass.range(0,cute.ceil_div(count,self.threads),unroll=1):
                element=tidx+item*self.threads
                if element<count:
                    key=keys[base+element]
                    if (key&mask)==wanted:thresholds[expert]=key

    @cute.kernel
    def kernel(self,sources,targets,gains,surplus,deficit,slots,loads,phase,
               counts,offsets,keys,thresholds,source_mask,target_mask,result,new_loads,new_phase):
        tidx,_,_=cute.arch.thread_idx()
        expert,_,_=cute.arch.block_idx()
        if cutlass.const_expr(self.stride>0):
            count=counts[expert]
            base=Int32(expert*self.stride)
            # All threads must see the old cursor before clearing for targets.
            cute.arch.sync_threads()
        else:
            base=offsets[expert]
            count=offsets[expert+1]-base
        if cutlass.const_expr(self.fused and not self.target):
            if tidx==0:counts[expert]=Int32(0)
        quotas=deficit if self.target else surplus
        take=Int32(quotas[expert])
        if cutlass.const_expr(self.stride > 0):
            # Target application needs all keys even if the whole bin fits
            # its quota. Source selection only needs oversubscribed keys.
            if count > self.stride and (self.target or count > take):
                # Rare overflow: compact this expert again into the shared tail.
                # Each pass needs at most m keys, with independent allocation
                # cursors. Source and target selection run in separate launches.
                state=cutlass.memory.SmemAllocator().allocate_tensor(Int32,cute.make_layout((2,)))
                if tidx==0:
                    state[0]=cute.arch.atomic_add(offsets.iterator+int(self.target),count)
                    state[1]=Int32(0)
                cute.arch.sync_threads()
                base=self.stride*self.e+state[0]
                groups=targets if self.target else sources
                for tile in cutlass.range(0,cute.ceil_div(self.m,self.threads),unroll=1):
                    idx=tile*self.threads+tidx
                    if idx<self.m:
                        if groups[idx]==expert:
                            if self.active(groups,gains,quotas,source_mask,idx):
                                pos=cute.arch.atomic_add(state.iterator+1,Int32(1))
                                keys[base+pos]=self.key(gains,idx)
                cute.arch.sync_threads()
        if count>take and take>0:
            smem=cutlass.memory.SmemAllocator()
            hist=smem.allocate_tensor(Int32,cute.make_layout((16,)))
            prefix=smem.allocate_tensor(Uint64,cute.make_layout((1,)))
            rank=smem.allocate_tensor(Int32,cute.make_layout((1,)))
            cached=cute.make_rmem_tensor((max(1,self.items),),Uint64)
            cached.fill(Uint64(0))
            if count<=self.capacity:
                for item in cutlass.range_constexpr(self.items):
                    element=tidx+item*self.threads
                    if element<count:cached[item]=keys[base+element]
            if tidx==0:prefix[0]=Uint64(0);rank[0]=take-1
            if cutlass.const_expr(self.early_exit):
                done=smem.allocate_tensor(Int32,cute.make_layout((1,)))
                if tidx==0:done[0]=Int32(0)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.early_exit):
                # The CTA agrees on done after each digit. Stop the entire
                # loop once there is a unique key, then recover its low bits.
                step=Int32(0)
                while step<16 and done[0]==0:
                    if cutlass.const_expr(self.combine_stop):
                        self.radix_pass(keys,cached,base,count,expert,hist,prefix,rank,tidx,step,done)
                    else:
                        self.radix_pass(keys,cached,base,count,expert,hist,prefix,rank,tidx,step)
                        shift=60-step*4
                        if tidx==0:
                            chosen=Int32((prefix[0]>>Uint64(shift))&Uint64(15))
                            if hist[chosen]==1:done[0]=Int32(1)
                        cute.arch.sync_threads()
                    step+=1
                if done[0]!=0:
                    self.recover_unique_key(keys,cached,base,count,expert,prefix,
                                            thresholds,tidx,64-4*step)
                else:
                    if tidx==0:thresholds[expert]=prefix[0]
            else:
                for step in cutlass.range(0,16,unroll=1):
                    self.radix_pass(keys,cached,base,count,expert,hist,prefix,rank,tidx,step)
                if tidx==0:thresholds[expert]=prefix[0]
        else:
            if tidx==0:thresholds[expert]=Uint64(0)
        if cutlass.const_expr(self.stride > 0 and self.target):
            # Each proposal is in one bin and the low word stores ~index.
            # Wait for the selected key, including the unique-prefix case.
            cute.arch.sync_threads()
            threshold = thresholds[expert]
            for tile in cutlass.range(0, cute.ceil_div(count, self.threads), unroll=1):
                element = tile * self.threads + tidx
                if element < count:
                    key = keys[base + element]
                    if key >= threshold:
                        index = Int32(Uint64(0xffffffff) - (key & Uint64(0xffffffff)))
                        self.apply(index, True, slots, targets, sources, result, new_loads)


@lru_cache(maxsize=128)
def compile_quota_cached(m,e,k,threads=128,items=8,early_exit=False,fused=False):
    """Same 17-tensor ABI as segmented ``compile_quota``.

    ``items=0, early_exit=False`` returns the original implementation. All
    fused variants also remove the separate target count and apply launches.
    """
    if type(items) is not int or items not in (0,4,8,16):
        raise ValueError('Cached quota selection items must be 0/4/8/16')
    if type(early_exit) is not bool:raise TypeError('early_exit must be bool')
    if type(fused) is not bool:raise TypeError('fused must be bool')
    if items==0 and not early_exit:return compile_quota(m,e,k,threads,True)
    kernels=[CachedQuotaSelect(m,e,k,threads,items,target,early_exit,fused) for target in (False,True)]
    if fused:
        # The 256 x 4 radix variant spends the same 1024 cached keys
        # across twice as many lanes. Keep the pointwise passes at 128
        # and aggregate the more contended source atomics by peer group.
        grouped=threads==256 and items==4 and early_exit
        def stage(mode,target=False):
            if grouped and not target and mode in ('count','scatter'):
                mode='group_'+mode
            return QuotaKernel(m,e,k,128 if grouped else threads,mode,target)
        return compile_quota_kernels(m,e,(
            stage('init'),stage('count'),stage('prefix'),stage('scatter'),kernels[0],
            stage('mark_count'),stage('prefix',True),stage('scatter',True),kernels[1],
            stage('mark_apply',True),
        ))
    stages=list(compile_quota(m,e,k,threads,True))
    stages[4],stages[9]=compile_quota_kernels(m,e,kernels)
    return tuple(stages)


@lru_cache(maxsize=8)
def compile_quota_direct_bins(m,e,k,stride,combine_stop=False,cache_items=4):
    """Five exact stages using e fixed bins and m overflow keys."""
    if not 0 < stride or e*stride+m >= 2**31:
        raise ValueError("Invalid direct quota key workspace")

    def stage(mode,target=False):
        return QuotaKernel(m,e,k,128,mode,target,stride=stride)

    def select(target):
        return CachedQuotaSelect(m,e,k,256,cache_items,target,True,True,
                                 stride=stride,combine_stop=combine_stop)

    return compile_quota_kernels(m,e,(
        stage('init'),stage('group_scatter'),select(False),
        stage('mark_count'),select(True),
    ),key_count=e*stride+m)
