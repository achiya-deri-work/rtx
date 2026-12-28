"""GPU-controlled fixed-K routing with CuTe selection and cuda-python graphs.

Compiler-visible proposal arithmetic retains the qualified BiMoE policy. No
production path builds CUDA C++ or depends on CUB/NVCC.
"""
from dataclasses import dataclass
from threading import RLock
from concurrent.futures import ThreadPoolExecutor
from weakref import WeakValueDictionary
import torch
from . import _routing_reference as reference
from .routing import QB_BACKENDS, _byte_columns, _fused_columns, _wide_columns
from .runtime import BoundedCache,tensor_storage_bytes,runner_cache_limit,runner_cache_byte_limit
from ._managed import guard_submission
from .routing_workspace import _current as _serial_workspace
from ._routing_topk import _repair_targets, _select_row, repair_four, repair_max

_quota_stages=BoundedCache(runner_cache_limit('quota',128,namespace='ROUTING'))
_quantile_stages=BoundedCache(runner_cache_limit('quantile',128,namespace='ROUTING'))
_plans=BoundedCache(runner_cache_limit('hard',namespace='ROUTING'),
                    max_bytes=runner_cache_byte_limit('hard',namespace='ROUTING'),sizeof=tensor_storage_bytes)

# Accessed under _plans._lock. Only a live plan can keep its compiled
# functions alive. Conditional graphs and all mutable storage stay private.
_inference_stages = WeakValueDictionary()


@dataclass(frozen=True)
class _CompiledStages:
    initialize: object
    body: object
    early: object | None


def _inference_key(plan_key, scores):
    if not torch.is_inference_mode_enabled():
        return None
    # Drop just owner_id. Keep the physical device, stream and every solver
    # option, including the threshold and split-repair budget.
    return (*plan_key[:2], *plan_key[3:], scores.stride(), torch.get_default_dtype(),
            torch.are_deterministic_algorithms_enabled())


def _compile_body(function,examples):
    """Static nondifferentiable FX -> Inductor, without Dynamo guard caches.

    Shape/stream plan construction must not consume the application's per-code
    object recompile allowance. All captures happen below this private boundary.
    """
    from torch.fx.experimental.proxy_tensor import make_fx
    graph=make_fx(function,tracing_mode='fake')(*examples)
    return torch._inductor.compile(graph,list(examples),options={'triton.cudagraphs':False})


@torch.library.custom_op('rtx_routing::quantile',mutates_args=(),device_types='cuda')
def quantile(matrix:torch.Tensor,rank:int,threads:int,column:bool)->torch.Tensor:
    if matrix.ndim not in (2,3) or matrix.dtype!=torch.float32 or not matrix.is_contiguous():
        raise ValueError('Quantile requires contiguous CUDA FP32 [N,E] or [B,N,E]')
    n,e=matrix.shape[-2:]
    pools=matrix.shape[0] if matrix.ndim==3 else 1
    if matrix.ndim==3 and not (column and threads==1024 and _byte_columns(n,e)
                              and pools>=1 and matrix.numel()<2**31):
        raise ValueError('Batched quantiles require eligible wide columns')
    length=n if column else e
    if (threads not in (64,128,256) and not (column and threads==1024 and _wide_columns(n,e))) or not 0<=rank<length:
        raise ValueError('Unsupported native quantile geometry/rank')
    with torch.cuda.device(matrix.device):
        from .routing import _validate_native_device
        from .runtime import load_kernel_symbol
        _validate_native_device(matrix.device.index)
        compile_quantile=load_kernel_symbol('routing_selection','compile_quantile')
        result=torch.empty(pools*e if column else n,device=matrix.device,dtype=torch.float32)
        key=('quantile',matrix.device.index,n,e,rank,threads,column,pools)
        function=_quantile_stages.get(key)
        if function is None:
            if torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm routing quantiles before capture')
            function=compile_quantile(n,e,rank,threads,column,threads==1024,direct=threads==1024,pools=pools)
            _quantile_stages[key]=function
        function(matrix.view(-1),result)
    return result.view(pools,e) if matrix.ndim==3 else result


@quantile.register_fake
def _quantile_fake(matrix,rank,threads,column):
    if matrix.ndim==3:return matrix.new_empty((matrix.shape[0],matrix.shape[2]))
    return torch.empty(matrix.shape[1] if column else matrix.shape[0],device=matrix.device,dtype=matrix.dtype)


@torch.library.custom_op('rtx_routing::warp_quantile_into',mutates_args=('out',),device_types='cuda')
def warp_quantile_into(source:torch.Tensor,out:torch.Tensor,n:int,e:int,rank:int,threads:int)->None:
    with torch.cuda.device(source.device):
        from .routing import _validate_native_device
        from .runtime import load_kernel_symbol
        _validate_native_device(source.device.index)
        key=('warp_quantile',source.device.index,n,e,rank,threads)
        function=_quantile_stages.get(key)
        if function is None:
            if torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm warp quantiles before capture')
            compile_warp_quantile=load_kernel_symbol('routing_selection','compile_warp_quantile')
            function=compile_warp_quantile(n,e,rank,threads)
            _quantile_stages[key]=function
        function(source,out)


@warp_quantile_into.register_fake
def _warp_quantile_fake(source,out,n,e,rank,threads):
    return None


def warp_quantile(matrix,rank,threads):
    if matrix.ndim!=2 or matrix.dtype!=torch.float32 or not matrix.is_contiguous():
        raise ValueError('Warp quantile requires contiguous CUDA FP32 [N,E]')
    n,e=matrix.shape
    if n<1 or not 1<=e<=128 or not 0<=rank<e or threads not in (64,128,256):
        raise ValueError('Unsupported warp quantile geometry/rank')
    result=torch.empty(n,device=matrix.device,dtype=torch.float32)
    warp_quantile_into(matrix.view(-1),result,n,e,rank,threads)
    return result


@torch.library.custom_op('rtx_routing::fused_prices_into',mutates_args=('scratch','out'),device_types='cuda')
def fused_prices_into(values:torch.Tensor,prices:torch.Tensor,scratch:torch.Tensor,out:torch.Tensor,
                      k:int,threads:int)->None:
    """Read FP32 row scores and prices. Write the expert-major grid and next prices."""
    if values.ndim!=2:
        raise ValueError('Expected flat [N,E] scores')
    n,e=values.shape
    if (not _fused_columns(n,e) or not 0<k<e or n*k%e or threads not in (64,128,256)
            or prices.shape!=(e,) or out.shape!=(e,) or scratch.shape!=(e,n)
            or any(t.device!=values.device or not t.is_contiguous() or t.dtype!=torch.float32
                   for t in (values,prices,scratch,out))):
        raise ValueError('Invalid fused QB geometry or FP32 workspace')
    with torch.cuda.device(values.device):
        from .routing import _validate_native_device
        from .runtime import load_kernel_symbol
        _validate_native_device(values.device.index)
        key=('fused_prices',values.device.index,n,e,k,threads)
        function=_quantile_stages.get(key)
        if function is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Warm fused QB before capture')
            factory=load_kernel_symbol('routing_selection','compile_fused_prices')
            function=factory(n,e,k,threads)
            _quantile_stages[key]=function
        function(values.view(-1),prices,scratch.view(-1),out)


@fused_prices_into.register_fake
def _fused_prices_fake(values,prices,scratch,out,k,threads):
    pass


def _native_row_selection(backend,e):
    # Wide flat rows keep the radix QB cutoff and use CTA top-k for assignments.
    return backend in ('native_warp','native_warp_wide','native_warp_fused') or (backend=='native' and e>128)


def _initialize_native(scores,k,iterations,backend,threads):
    n,e=scores.shape
    if k==e:
        ids=torch.arange(e,device=scores.device).expand(n,-1)
        return ids,reference.assignment_loads(ids,e)
    values=scores+reference._deterministic_tie_break(n,e,device=scores.device,magnitude=1e-7)
    prices=torch.zeros(e,device=scores.device,dtype=torch.float32)
    capacity=n*k//e
    fused=backend=='native_warp_fused' and _fused_columns(n,e)
    wide=backend in ('native_warp_wide','native_warp_fused') and _wide_columns(n,e)
    for _ in range(iterations):
        if fused:
            out=torch.empty_like(prices)
            scratch=values.new_empty((e,n))
            fused_prices_into(values,prices,scratch,out,k,threads)
            prices=out
            continue
        margins=values-prices[None,:]
        if backend in ('native_warp','native_warp_wide','native_warp_fused'):cutoff=warp_quantile(margins,k,threads)[:,None]
        elif backend=='native':cutoff=quantile(margins,k,threads,False)[:,None]
        else:cutoff=torch.topk(margins,k+1,dim=1).values[:,k:k+1]
        prices=quantile(values-cutoff,capacity,1024 if wide else threads,True)
    _,ids=_select_row(values-prices[None,:],k,_native_row_selection(backend,e))
    return ids,reference.assignment_loads(ids,e)


def repair_step(scores, tie_break, current, loads, phase, token):
    """One functional round, matching repair_balanced_assignment verbatim."""
    n, e = scores.shape
    k = current.shape[1]
    capacity = n*k//e
    pool_size = min(e, max(2*k, 16))
    surplus = (loads-capacity).clamp_min(0)
    deficit = (capacity-loads).clamp_min(0)
    held = torch.zeros_like(scores, dtype=torch.bool).scatter(1, current, True)
    eligible = (deficit[None, :] > 0) & ~held
    pool_values, pool_targets = torch.topk(
        (scores+tie_break).masked_fill(~eligible, float('-inf')), pool_size, dim=1)
    proposal_hash = (token*1_103_515_245 + pool_targets*12_345
                     + token*pool_targets*1_013_904_223
                     + phase*(pool_targets*2_654_435_761+2_246_822_519)) % 104_729
    diverse = torch.topk(proposal_hash.float().masked_fill(
        ~torch.isfinite(pool_values), float('-inf')), k, dim=1).indices
    targets = torch.where(phase >= 16, pool_targets.gather(1, diverse), pool_targets[:, :k])
    target_values = torch.where(phase >= 16, pool_values.gather(1, diverse), pool_values[:, :k])
    source_values, source_slots = torch.sort(
        scores.gather(1, current).masked_fill(surplus[current] <= 0, float('inf')),
        dim=1, stable=True)
    sources = current.gather(1, source_slots)
    gains = (target_values-source_values).flatten()
    source_accepted = reference._quota_accept(sources.flatten(), gains, surplus)
    target_accepted = reference._quota_accept(
        targets.flatten(), gains.masked_fill(~source_accepted, float('-inf')), deficit)
    accepted = source_accepted & target_accepted & torch.isfinite(gains)
    result = current.scatter(1, source_slots,
        torch.where(accepted.reshape(n,k), targets, sources))
    moved = accepted.to(torch.int64)
    new_loads = loads.scatter_add(0, sources.flatten(), -moved).scatter_add(0, targets.flatten(), moved)
    return result, new_loads, phase+1


def _quota_stride(m, e, k, segmented, items, threads, early):
    # 8K E32 and the 2×/4× 15-sequence repair groups. Extra workspace
    # is 0.5, 1.875 or 3.75 MiB. Overflows use the original m-key tail.
    if (segmented and early and (k, items, threads) == (4, 4, 256)
            and (m, e) in ((32768, 32), (61440, 120), (122880, 240))):
        return 2048
    return 0


def _quota_factory(m, e, k, segmented, items, threads, early, stride=None):
    if stride is None:
        stride = _quota_stride(m, e, k, segmented, items, threads, early)
    if stride:
        return "routing_quota_cached", "compile_quota_direct_bins", (m, e, k, stride)
    if segmented and (items or early):
        fused = early and (threads, items) in ((128, 8), (256, 4))
        return "routing_quota_cached", "compile_quota_cached", (m, e, k, threads, items, early, fused)
    return "routing_selection", "compile_quota", (m, e, k, threads, segmented)


def prepare_quota(m,e,device,k=1,segmented=True,cache_items=0,threads=128,early_exit=False,bin_stride=-1):
    # The segmented prefix scan tiles the vector of (pool, expert) counts.
    limit = 4096 if segmented and early_exit and (threads, cache_items) == (256, 4) else 1024
    if not 1<=e<=limit or not 0<=m<2**31:raise ValueError('Invalid quota segment or proposal count')
    dev=torch.device(device)
    if dev.type!='cuda':raise ValueError('CUDA device required')
    if not segmented and m>4096:raise ValueError('Direct quota implementation supports at most 4096 proposals')
    if cache_items not in (0,4,8,16) or threads not in (64,128,256) or type(early_exit)is not bool:
        raise ValueError('Invalid quota cache/thread/early-exit geometry')
    cache_items=cache_items if segmented else 0
    early_exit=early_exit if segmented else False
    if bin_stride != -1 and not (
        segmented and early_exit and (k, cache_items, threads) == (4, 4, 256)
        and 0 <= bin_stride <= 4096 and m + e * bin_stride < 2**31
    ):
        raise ValueError("Invalid direct quota bins")
    stride=bin_stride if bin_stride != -1 else _quota_stride(m,e,k,segmented,cache_items,threads,early_exit)
    key=('quota',stride,dev.index if dev.index is not None else torch.cuda.current_device(),m,e,k,segmented,cache_items,threads,early_exit)
    stages=_quota_stages.get(key)
    if stages is None:
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('Prepare quota workspace before capture')
        from .runtime import load_kernel_symbol
        module, symbol, args = _quota_factory(m, e, k, segmented, cache_items, threads, early_exit, stride)
        stages = load_kernel_symbol(module, symbol)(*args)
        _quota_stages[key]=stages
    return stages


@torch.library.custom_op('rtx_routing::quota_apply',mutates_args=(),device_types='cuda')
def quota_apply(sources:torch.Tensor,targets:torch.Tensor,gains:torch.Tensor,
                surplus:torch.Tensor,deficit:torch.Tensor,slots:torch.Tensor,
                loads:torch.Tensor,phase:torch.Tensor,segmented:bool=True,cache_items:int=0,
                threads:int=128,early_exit:bool=False,bin_stride:int=-1)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    if slots.ndim!=2 or loads.ndim!=1 or phase.ndim!=0:raise ValueError('Invalid state shapes')
    n,k=slots.shape;m=n*k;e=loads.numel()
    integer_inputs=(sources,targets,surplus,deficit,slots,loads,phase)
    if any(v.dtype!=torch.int64 for v in integer_inputs) or gains.dtype!=torch.float32:
        raise ValueError('Expected int64 metadata and FP32 gains')
    if any(v.device!=sources.device or not v.is_contiguous() for v in (*integer_inputs,gains)):
        raise ValueError('Contiguous inputs on one CUDA device required')
    if any(v.shape!=(m,) for v in (sources,targets,gains)) or surplus.shape!=(e,) or deficit.shape!=(e,):
        raise ValueError('Proposal/state size mismatch')
    if m==0:raise ValueError('Positive routing work required')
    stages=prepare_quota(m,e,sources.device,k,segmented,cache_items,threads,early_exit,bin_stride);device=sources.device
    counts=torch.empty(e,device=device,dtype=torch.int32)
    offsets=torch.empty(e+1,device=device,dtype=torch.int32)
    stride=bin_stride if bin_stride != -1 else _quota_stride(m,e,k,segmented,cache_items,threads,early_exit)
    keys=torch.empty(m+e*stride,device=device,dtype=torch.uint64)
    thresholds=torch.empty(e,device=device,dtype=torch.uint64)
    source_mask=torch.empty(m,device=device,dtype=torch.bool);target_mask=torch.empty_like(source_mask)
    result=torch.empty((n,k),device=device,dtype=torch.int64)
    new_loads=torch.empty_like(loads);new_phase=torch.empty_like(phase)
    arguments=(sources,targets,gains,surplus,deficit,slots.view(-1),loads,phase.view(-1),
               counts,offsets,keys,thresholds,source_mask,target_mask,result.view(-1),new_loads,new_phase.view(-1))
    for stage in stages:stage(*arguments)
    return result,new_loads,new_phase


@quota_apply.register_fake
def fake_apply(sources,targets,gains,surplus,deficit,slots,loads,phase,segmented=True,cache_items=0,threads=128,early_exit=False,bin_stride=-1):
    return torch.empty(slots.shape,device=slots.device,dtype=torch.int64),torch.empty_like(loads),torch.empty_like(phase)


def _early_max_threads(n, e, k):
    # Qualified on the flat Edu solver. Leave pooled, wide and late policies intact.
    return 128 if (n, e, k) == (51200, 100, 4) else 0


def _repair_step_fused(scores, tie_break, current, loads, phase, token,segmented=True,cache_items=0,
                       threads=128,early_exit=False,stage='mixed',native_topk=False,wide_repair=False,narrow_repair=False,early_selector=None):
    """One functional round, matching repair_balanced_assignment verbatim."""
    n, e = scores.shape
    k = current.shape[1]
    capacity = n * k // e
    pool_size = min(e, max(2 * k, 16))
    surplus = (loads - capacity).clamp_min(0)
    deficit = (capacity - loads).clamp_min(0)
    max_threads = _early_max_threads(n, e, k) if not wide_repair else 0
    min_experts = 16 if narrow_repair else 33
    max_experts = 128 if wide_repair or max_threads else 64
    if (stage == "early" and native_topk and k == 4
            and min_experts <= e <= max_experts and n * e < 2**31):
        if early_selector is not None:
            targets,target_values=early_selector(scores,tie_break,current,loads)
        elif max_threads:
            targets,target_values=repair_max(scores,tie_break,current,loads,max_threads)
        else:
            targets,target_values=repair_four(scores,tie_break,current,deficit)
    else:
        held = torch.zeros_like(scores, dtype=torch.bool).scatter(1, current, True)
        eligible = (deficit[None, :] > 0) & ~held
        proposals=(scores + tie_break).masked_fill(~eligible, float('-inf'))
        pool_values,pool_targets=_select_row(proposals,pool_size,native_topk)
        targets,target_values=_repair_targets(pool_values,pool_targets,token.view(-1),phase,k,stage,native_topk)
    source_values, source_slots = torch.sort(scores.gather(1, current).masked_fill(surplus[current] <= 0, float('inf')), dim=1, stable=True)
    sources = current.gather(1, source_slots)
    gains = (target_values - source_values).flatten()
    return quota_apply(sources.flatten(),targets.flatten(),gains,surplus,deficit,source_slots,loads,phase,segmented,cache_items,threads,early_exit)


def _repair_step_direct(scores,tie_break,current,loads,phase,token):
    return _repair_step_fused(scores,tie_break,current,loads,phase,token,False)


def _repair_step_packed(scores,tie_break,current,loads,phase,token):
    return _repair_step_fused(scores,tie_break,current,loads,phase,token,True)


def _repair_step_segmented(scores,tie_break,current,loads,phase,token):
    # Tiny proposal sets favor the reference's specialized short sorts.
    if current.numel()<1024:
        return repair_step(scores,tie_break,current,loads,phase,token)
    return _repair_step_fused(scores,tie_break,current,loads,phase,token)


@dataclass(init=False)
class HardRoutingPlan:
    scores:torch.Tensor
    current:torch.Tensor
    loads:torch.Tensor
    phase:torch.Tensor
    tie:torch.Tensor
    token:torch.Tensor

    def __init__(self,scores,k,qb_rounds,rounds,segmented=True,quota_threshold=1024,qb_backend='torch',qb_threads=128,
                 quota_cache_items=0,quota_threads=128,quota_early_exit=False,*,stages=None,wide_repair=False,narrow_repair=False,pools=1,bin_stride=-1,workspace=None):
        from ._resources import install_graph_resource_tracking
        install_graph_resource_tracking()
        self.n,self.e=scores.shape;self.k=k
        if pools != 1 and (not stages or pools < 1 or self.n % pools or self.n*k % (pools*self.e)):
            raise ValueError("Fixed pools require matching compiled stages and integral quotas")
        groups = pools*self.e
        self.stream=torch.cuda.current_stream(scores.device)
        self.graph=None
        self.lock=RLock()
        self.scores=torch.empty_like(scores)
        self.current=torch.empty((self.n,k),device=scores.device,dtype=torch.int64)
        self.loads=torch.empty(groups,device=scores.device,dtype=torch.int64)
        self.phase=torch.zeros((),device=scores.device,dtype=torch.int64)
        arena = workspace.arena(scores, self.stream) if workspace is not None else None
        if arena is None:
            self.tie=reference._deterministic_tie_break(self.n,self.e,device=scores.device,magnitude=1e-6)
            self.token=torch.arange(self.n,device=scores.device,dtype=torch.int64)[:,None]
        else:
            self.tie, self.token = arena.tie, arena.token
        self.scores.copy_(scores)
        if qb_backend not in QB_BACKENDS:raise ValueError('Invalid QB backend')
        if qb_backend in ('native_warp','native_warp_wide','native_warp_fused') and self.e>128:raise ValueError('Warp QB row selection supports at most 128 experts')
        packed=segmented and self.n*k>=quota_threshold
        native_topk=_native_row_selection(qb_backend,self.e) and k<self.e
        def compile_stage(stage):
            def body(*arguments):
                return _repair_step_fused(*arguments,segmented=packed,cache_items=quota_cache_items,
                                          threads=quota_threads,early_exit=quota_early_exit,
                                          stage=stage,native_topk=native_topk,
                                          wide_repair=wide_repair,narrow_repair=narrow_repair)
            return _compile_body(body,(self.scores,self.tie,self.current,self.loads,self.phase,self.token))
        prepare_quota(self.n*k,groups,scores.device,k,packed,quota_cache_items,quota_threads,quota_early_exit,bin_stride)
        e=self.e
        def initialize(value):
            if qb_backend!='torch':return _initialize_native(value,k,qb_rounds,qb_backend,qb_threads)
            assignments,_=reference.dual_price_assignment(value,top_k=k,iterations=qb_rounds)
            return assignments,reference.assignment_loads(assignments,e)
        split=native_topk and rounds>16
        if stages is None:
            stages = _CompiledStages(
                _compile_body(initialize, (self.scores,)),
                compile_stage('late' if split else 'early' if native_topk else 'mixed'),
                compile_stage('early') if split else None,
            )
        self.stages = stages
        self.initialize_op, self.body_op, self.early_op = stages.initialize, stages.body, stages.early
        capture = arena.stream if arena is not None else torch.cuda.Stream(device=scores.device)
        pools = arena.pools if arena is not None else (None, None, None)
        capture.wait_stream(self.stream)
        with torch.no_grad(),torch.cuda.stream(capture):
            for _ in range(3):
                self.initialize()
                self.body()
                if split:self.body(self.early_op)
            self.initializer_graph=torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.initializer_graph,stream=capture,pool=pools[0]):self.initialize()
            self.body_graph=torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.body_graph,stream=capture,pool=pools[1]):self.body()
            if split:
                early_graph=torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(early_graph,stream=capture,pool=pools[2]):self.body(self.early_op)
        self.stream.wait_stream(capture);capture.synchronize()
        from ._routing_graph import ConditionalRoutingGraph
        early=None
        if split:
            from .kernels.routing_selection import compile_condition
            early=(early_graph,compile_condition(groups,self.n*k//groups,16))
        self.graph=ConditionalRoutingGraph(self.initializer_graph,self.body_graph,self.loads,self.phase,
                                           groups,self.n*k//groups,rounds,scores.device.index,early=early)

    def initialize(self):
        assignments,loads=self.initialize_op(self.scores)
        self.current.copy_(assignments);self.loads.copy_(loads);self.phase.zero_()

    def body(self,op=None):
        current,loads,phase=(self.body_op if op is None else op)(self.scores,self.tie,self.current,self.loads,self.phase,self.token)
        self.current.copy_(current);self.loads.copy_(loads);self.phase.copy_(phase)

    def __call__(self,scores):
        out=torch.empty_like(self.current)
        self.launch_into(scores,out)
        return out

    def launch_into(self,scores,out):
        """Launch into caller-owned IDs; no hot Torch allocation or arithmetic.

        Conditional graph nodes require fixed-address internal state. That
        state belongs to this bounded, stream-local cold plan; it never escapes
        as a returned alias. Only the immutable graph is submitted here.
        """
        stream=torch.cuda.current_stream(scores.device).cuda_stream
        if stream!=self.stream.cuda_stream:raise RuntimeError('Internal routing plan stream mismatch')
        if (out.shape!=(self.n,self.k) or out.dtype!=torch.int64
                or out.device!=scores.device or not out.is_contiguous()):
            raise ValueError('Hard routing output must be contiguous CUDA int64 [N,K]')
        # Native copies, graph submission and extraction are one host-critical
        # section. Hidden mutable state never escapes as an aliased output.
        with self.lock:
            from ._routing_graph import copy_async
            copy_async(self.scores.data_ptr(),scores.data_ptr(),scores.numel()*4,stream)
            self.graph.launch(stream)
            copy_async(out.data_ptr(),self.current.data_ptr(),out.numel()*8,stream)

    def __del__(self):
        if getattr(self,'graph',None) is not None:
            try:self.stream.synchronize()
            except Exception:pass
            try:self.graph.close()
            except Exception:pass
            self.graph=None


def _get_plan(scores,k,qb_rounds,rounds,segmented,owner_id,quota_threshold=1024,qb_backend='torch',qb_threads=128,
              quota_cache_items=0,quota_threads=128,quota_early_exit=False,*,pool_builder=None,share_pool_stages=False):
    if scores.dtype!=torch.float32 or scores.ndim!=2 or not scores.is_contiguous():
        raise ValueError('Hard routing requires contiguous CUDA FP32 scores')
    reference.uniform_capacity(*scores.shape,k)
    if min(qb_rounds,rounds)<1:raise ValueError('Invalid schedule budgets')
    from .routing import _validate_native_device
    _validate_native_device(scores.device.index)
    from ._managed import install
    install()
    stream=torch.cuda.current_stream(scores.device).cuda_stream
    packed=segmented and scores.shape[0]*k>=quota_threshold
    if not packed:quota_cache_items=0;quota_early_exit=False
    key=(scores.device.index,stream,owner_id,*scores.shape,k,qb_rounds,rounds,segmented,quota_threshold,qb_backend,qb_threads,
         quota_cache_items,quota_threads,quota_early_exit)
    workspace = _serial_workspace.get() if pool_builder is None else None
    if workspace is not None:
        # A cache hit must never import another capture owner's arena.
        key = (*key, workspace.key)
    if pool_builder is not None:
        key=(*key,pool_builder)
    with _plans._lock:
        plan=_plans.get(key)
        if plan is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Warm BalancedRouter before manual CUDA graph capture')
            caller_stream=torch.cuda.current_stream(scores.device)
            # Only opt in builders whose code depends exclusively on the
            # keyed policy and input geometry. Each owner still captures
            # a private conditional graph over fresh score and quota buffers.
            reusable = pool_builder is None or share_pool_stages
            code_key = _inference_key(key, scores) if reusable else None
            stages = _inference_stages.get(code_key) if code_key is not None else None
            def prepare():
                # Cold extension preparation must not inherit below-autograd
                # or SchemaCheck TLS from the custom-op dispatcher.
                with torch.cuda.device(scores.device),torch.cuda.stream(caller_stream),torch.no_grad():
                    if pool_builder is not None:
                        if stages is not None:
                            return pool_builder(scores, stages=stages)
                        return pool_builder(scores)
                    return HardRoutingPlan(scores,k,qb_rounds,rounds,segmented,quota_threshold,qb_backend,qb_threads,
                                           quota_cache_items,quota_threads,quota_early_exit,stages=stages,workspace=workspace)
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='rtx-routing-prepare') as worker:
                plan=worker.submit(prepare).result()
            _plans[key]=plan
            if code_key is not None:
                _inference_stages[code_key] = plan.stages
    return plan


def _schedule(scores,k,qb_rounds,rounds,segmented,owner_id,quota_threshold=1024,qb_backend='torch',qb_threads=128,
              quota_cache_items=0,quota_threads=128,quota_early_exit=False):
    return _get_plan(scores,k,qb_rounds,rounds,segmented,owner_id,quota_threshold,qb_backend,qb_threads,
                     quota_cache_items,quota_threads,quota_early_exit)(scores)


@torch.library.custom_op('rtx_routing::hard_schedule_into',mutates_args=('out',),device_types='cuda')
@guard_submission
def hard_schedule_into(scores:torch.Tensor,out:torch.Tensor,k:int,qb_rounds:int,rounds:int,
                       segmented:bool=True,owner_id:int=0,quota_threshold:int=1024,
                       qb_backend:str='torch',qb_threads:int=128,quota_cache_items:int=0,
                       quota_threads:int=128,quota_early_exit:bool=False)->None:
    with torch.cuda.device(scores.device):
        plan=_get_plan(scores,k,qb_rounds,rounds,segmented,owner_id,quota_threshold,qb_backend,qb_threads,
                       quota_cache_items,quota_threads,quota_early_exit)
        plan.launch_into(scores,out)


@hard_schedule_into.register_fake
def _hard_into_fake(scores,out,k,qb_rounds,rounds,segmented=True,owner_id=0,
                    quota_threshold=1024,qb_backend='torch',qb_threads=128,quota_cache_items=0,quota_threads=128,quota_early_exit=False):
    pass


def dispatch_hard(scores,k,qb_rounds,rounds,segmented=True,owner_id=0,
                  quota_threshold=1024,qb_backend='torch',qb_threads=128,quota_cache_items=0,quota_threads=128,quota_early_exit=False):
    """Traceable output ownership around GPU-controlled fixed-policy routing."""
    out=torch.empty((scores.shape[0],k),device=scores.device,dtype=torch.int64)
    hard_schedule_into(scores,out,k,qb_rounds,rounds,segmented,owner_id,
                       quota_threshold,qb_backend,qb_threads,quota_cache_items,quota_threads,quota_early_exit)
    return out


@torch.library.custom_op('rtx_routing::hard_schedule',mutates_args=(),device_types='cuda')
@guard_submission
def hard_schedule(scores:torch.Tensor,k:int,qb_rounds:int,rounds:int,segmented:bool=True,owner_id:int=0,
                  quota_threshold:int=1024,qb_backend:str='torch',qb_threads:int=128,quota_cache_items:int=0,
                  quota_threads:int=128,quota_early_exit:bool=False)->torch.Tensor:
    with torch.cuda.device(scores.device):
        return _schedule(scores,k,qb_rounds,rounds,segmented,owner_id,quota_threshold,qb_backend,qb_threads,
                          quota_cache_items,quota_threads,quota_early_exit)


@hard_schedule.register_fake
def _hard_fake(scores,k,qb_rounds,rounds,segmented=True,owner_id=0,quota_threshold=1024,qb_backend='torch',qb_threads=128,
               quota_cache_items=0,quota_threads=128,quota_early_exit=False):
    return torch.empty((scores.shape[0],k),device=scores.device,dtype=torch.int64)


def _clear_runtime_caches(*,preserve_compiled=False):
    with _plans._lock:
        count=len(_plans);_plans.clear()
        _inference_stages.clear()
    if not preserve_compiled:_quota_stages.clear();_quantile_stages.clear()
    return {'hard_plans':count}
