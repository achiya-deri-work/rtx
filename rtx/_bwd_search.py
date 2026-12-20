"""Shape-derived, complete backward families shared by linear and MLP tuners."""
from dataclasses import replace
import math

from .kernels.mxfp8 import MXFP8Problem


def bf16_dw_challenger(config):
    """Change only weight-gradient arithmetic; keep the chosen dX kernels."""
    from .kernels.mxfp8_bwd import BF16_DW_BACKEND, MXFP8BwdMatmulConfig

    return replace(
        config,
        dw=MXFP8BwdMatmulConfig(a_orientation="transpose", b_orientation="transpose",
                               backend=BF16_DW_BACKEND),
        quant_schedule="per_matmul",
        operand_storage="separate",
        execution_order="dx_first" if config.execution_order == "interleaved"
        else config.execution_order,
    )


def reduction_chunk(length, parts, alignment):
    """Smallest aligned covering chunk; legality still rejects empty partitions."""
    return ((length + parts * alignment - 1) // (parts * alignment)) * alignment


def decomposed_leg(leg, problem):
    rows = max(32, math.gcd(128, problem.m, problem.n))
    quant = replace(leg.quant_a, scale_layout='row_major', native_scale_store='scalar',
                    transposed_tile_rows=rows, transposed_tile_k=32,
                    transposed_load_engine='register')
    gemm = replace(leg.gemm, tile_m=128, tile_n=128, tile_k=128,
        atom_layout_m=4, atom_layout_n=2, stages=2,
        scale_layout='row_major', scale_role='producer', epilogue='direct',
        epilogue_stages=1, store_vec=1, tiles_per_cta=1, tile_locality='raster')
    return replace(leg, backend='decomposed', quant_launches='separate', split_partition='uniform',
        quant_a=quant, quant_b=None, gemm=gemm, reduction='full_fp32',
        split_reduction=1, reduction_tile=0, workspace_epilogue='none',
        tile_scheduler='static', persistent_waves=1, tiles_per_cta=1,
        reuse_operand='none', tile_locality='raster')


def native_decomposed_leg(leg, problem):
    """Existing native layouts with orientation-aware quantizer tiles.

    A half-128 row extent can use MMA64 SFA and MMA128 SFB when N/K
    permit it. Keep each operand's numerical policy; never relax the native
    reduction-axis or transpose-layout contracts.
    """
    from .fp8 import _default_dynamic_prequant_config
    seed = _default_dynamic_prequant_config(problem)
    if seed is None or seed.gemm.scale_layout == 'row_major':
        return None
    def quant(config, rows, layout):
        return replace(config, scale_layout=layout, native_scale_store='scalar',
            transposed_tile_rows=max(32, math.gcd(128, rows)))
    candidate = replace(decomposed_leg(leg, problem),
        quant_a=quant(leg.quant_a, problem.m, seed.quant.scale_layout),
        quant_b=quant(leg.resolved_quant_b(), problem.n, seed.resolved_weight_quant().scale_layout),
        gemm=seed.gemm)
    return candidate if candidate.implementation_rejection(problem) is None else None


def split_leg(leg, length, parts, *, partition='uniform'):
    if parts == 1:
        return replace(leg, reduction='full_fp32', split_reduction=1,
                       reduction_tile=0, workspace_epilogue='none',split_partition='uniform')
    alignment = leg.gemm.tile_k if leg.backend=='decomposed' else leg.fused.bf16_tile_k
    return replace(leg, reduction='split_fp32_workspace', split_reduction=parts,
        reduction_tile=0 if partition=='balanced' else reduction_chunk(length,parts,alignment),
        split_partition=partition,workspace_epilogue='serial',
        fused=replace(leg.fused,epilogue='direct',epilogue_stages=1,store_vec=1),
        gemm=replace(leg.gemm,epilogue='direct',epilogue_stages=1,store_vec=1,tiles_per_cta=1))


def materialized_bwd_seed(problem,initial,parts=1):
    """Complete legal dX/dW family, including native dX and masked reductions.

    A composite operator must be able to enter both legs together: changing
    only one projection's backward can leave another dominant fused fallback.
    This is a starting candidate, not a timing winner or relaxed validator.
    """
    dx_problem=MXFP8Problem(problem.m,problem.k,problem.n)
    dw_problem=MXFP8Problem(problem.n,problem.k,problem.m)
    dx=native_decomposed_leg(initial.dx,dx_problem) or decomposed_leg(initial.dx,dx_problem)
    dw=decomposed_leg(initial.dw,dw_problem)
    dw=split_leg(dw,problem.m,parts)
    candidate=replace(initial,dx=dx,dw=dw,quant_schedule='per_matmul',stream_schedule='single',
                      execution_order='dx_first',operand_storage='separate')
    return candidate if candidate.implementation_rejection(problem) is None else None


def balanced_dw_candidates(problem,initial,sm_count=None):
    """Bounded long/narrow schedules; never a forced winner or precision change.

    Balanced partitions distribute complete K tiles with at most one tile of
    imbalance. The masked last tile retains every original logical element.
    Independent output geometry and split count are coupled proposals so a
    local search need not traverse empty-partition or illegal-geometry states.
    """
    if problem.m<=4096 or problem.n*problem.k>262144:
        return []
    p=MXFP8Problem(problem.n,problem.k,problem.m)
    leg=decomposed_leg(initial.dw,p)
    qb=replace(initial.dw.resolved_quant_b(),scale_layout='row_major',native_scale_store='scalar',
        transposed_tile_rows=leg.quant_a.transposed_tile_rows,transposed_tile_k=32,
        transposed_load_engine='register')
    leg=replace(leg,quant_b=None if qb==leg.quant_a else qb)
    choices=[]
    for tm,tn,am,an in ((128,128,4,2),(64,64,2,2),(64,128,2,2),(128,64,4,2)):
        geometry=replace(leg,gemm=replace(leg.gemm,tile_m=tm,tile_n=tn,
            atom_layout_m=am,atom_layout_n=an,persistent_waves=0))
        for parts in (2,4,8,16,32,64,128):
            if parts*problem.n*problem.k*4>128*1024**2:
                continue
            candidate=replace(initial,dw=split_leg(geometry,problem.m,parts,partition='balanced'),
                quant_schedule='per_matmul',stream_schedule='single',execution_order='dx_first',
                operand_storage='separate')
            if candidate.implementation_rejection(problem) is None:
                choices.append(candidate)
    native_choices=[]
    long_single_tile=p.m==p.n==128 and problem.m>=32768
    for tm,am,stages,layout,a_layout in (
            (128,4,2,'mma128','mma128'),
            (64,2,1,'mma64x128','mma64')):
        if p.m % tm or p.n % 128:
            continue
        # Both quantizers own their full packed K extent, even when the
        # last source tile is partial. TMA moves the scales with the FP8 data
        # and does not need a producer/consumer scale rendezvous per K tile.
        qa=replace(leg.quant_a,scale_layout=a_layout,transposed_tile_k=32)
        qn=replace(leg.resolved_quant_b(),scale_layout='mma128',transposed_tile_k=32)
        gemm=replace(leg.gemm,tile_m=tm,atom_layout_m=am,stages=stages,
                     scale_layout=layout,scale_role='tma',scale_load_vec=4,
                     scale_schedule='before_wait',scale_recycle='barrier',
                     scale_smem_store='scalar',scale_l2_prefetch='none',
                     scale_l1_evict='default',scale_cache='default')
        native=replace(leg,quant_a=qa,quant_b=None if qa==qn else qn,gemm=gemm)
        # Only expand the measured 128x128 long-reduction family.
        expand=long_single_tile and layout=='mma128'
        partitions=(8,16,32,64,128) if expand else (8,16,32,64)
        for parts in partitions:
            if parts*problem.n*problem.k*4>128*1024**2:
                continue
            candidate=replace(initial,dw=split_leg(native,problem.m,parts,partition='balanced'),
                quant_schedule='per_matmul',stream_schedule='single',execution_order='dx_first',
                operand_storage='separate')
            if candidate.implementation_rejection(problem) is None:
                native_choices.append(candidate)
                if expand:
                    # Coupled vector-load/tile proposal for narrow long dW.
                    # No recipe change: retain amax, rounding and FP32 policy
                    # of each original operand independently.
                    fields=dict(quant_vec=8,load_bits=128,quant_store_bits=32,
                        num_warps=8,persistent_waves=4,transposed_tile_rows=64,
                        transposed_tile_k=64,transposed_smem_padding=2)
                    vector_a,vector_b=replace(qa,**fields),replace(qn,**fields)
                    vector=replace(candidate,dw=replace(candidate.dw,quant_a=vector_a,
                        quant_b=None if vector_a==vector_b else vector_b))
                    if vector.implementation_rejection(problem) is None:
                        native_choices.append(vector)
    if sm_count:
        # One/two/four device waves are proposals, not occupancy predictions.
        def rank(c):
            g=c.dw.gemm
            ctas=((p.m+g.tile_m-1)//g.tile_m)*((p.n+g.tile_n-1)//g.tile_n)*c.dw.split_reduction
            return (ctas<sm_count,min(abs(math.log2(ctas/(sm_count*w))) for w in (1,2,4)))
        choices.sort(key=rank)
        native_choices.sort(key=rank)
        # For tiny grids, cover a new output tile and a memory-load schedule
        # instead of consuming both protected native slots on the same tile.
        # Pair native layouts only when both actually fit the logical shape.
        if long_single_tile:
            wide_vector=next((c for c in native_choices
                if c.dw.gemm.scale_layout=='mma128'
                and c.dw.quant_a.transposed_tile_rows==64
                and c.dw.quant_a.transposed_tile_k==64),None)
            asymmetric=next((c for c in native_choices
                if c.dw.gemm.scale_layout=='mma64x128'
                and c.dw.quant_a.transposed_tile_k==32),None)
            if wide_vector is not None and asymmetric is not None:
                prefix=[wide_vector,asymmetric]
                native_choices=prefix+[c for c in native_choices if c not in prefix]
    # Offer the transport change before spending a light budget on many
    # near-identical producer-staged split counts. Row-major remains legal on
    # non-native M/N, or when the tuner measures it faster.
    return native_choices+choices


def backward_structural_seeds(problem, initial, *, sm_count=None):
    """Reserve useful alternatives to underfilled unsplit dW, never a winner."""
    dw_problem = MXFP8Problem(problem.n,problem.k,problem.m)
    dx_problem = MXFP8Problem(problem.m,problem.k,problem.n)
    base = replace(initial,quant_schedule='per_matmul',stream_schedule='single',
                   execution_order='dx_first',operand_storage='separate')
    seeds = []
    # Interleave implementations: opening trials cover complete families.
    families = (decomposed_leg(base.dw,dw_problem), replace(base.dw,backend='fused'))
    for parts in (32,16,8,4,2,1):
        for leg in families:
            candidate = replace(base,dw=split_leg(leg,problem.m,parts))
            if candidate.implementation_rejection(problem) is None and candidate not in seeds:
                seeds.append(candidate)
    dx = decomposed_leg(base.dx,dx_problem)
    for current in (base, *seeds[:2]):
        candidate=replace(current,dx=dx)
        if candidate.implementation_rejection(problem) is None and candidate not in seeds:
            seeds.append(candidate)
    combined=next((c for c in seeds if c.dx.backend=='decomposed' and c.dw.backend=='decomposed'
                   and c.dw.split_reduction>1),None)
    if combined is not None:
        seeds.remove(combined)
        seeds.insert(1,combined)
    native_dx = native_decomposed_leg(base.dx, dx_problem)
    if native_dx is not None and seeds:
        candidate = replace(seeds[0], dx=native_dx)
        if candidate.implementation_rejection(problem) is None and candidate not in seeds:
            # Reach native dX + split materialized dW inside small budgets,
            # retaining the row-major and fused alternatives as candidates.
            seeds.insert(1,candidate)
    # Storage policy is a real axis, including the partial-call topology used
    # by recomputed MLPs. Never activate aliasing for overlapping/quad schedules.
    for current in tuple(seeds):
        for storage in ('serial_reuse','serial_reuse_partials'):
            candidate=replace(current,operand_storage=storage)
            if candidate.implementation_rejection(problem) is None and candidate not in seeds:
                seeds.append(candidate)
    balanced=balanced_dw_candidates(problem,initial,sm_count)
    if sm_count and problem.m>=32768 and balanced:
        dx=native_decomposed_leg(base.dx,dx_problem) or decomposed_leg(base.dx,dx_problem)
        complete=replace(balanced[0],dx=dx)
        if complete.implementation_rejection(problem) is None:
            seeds.insert(1,complete)
        if balanced[0].dw.gemm.scale_role=='tma':
            first=balanced[0].dw
            # The tiny-grid opening explicitly interleaves native layouts.
            # Elsewhere preserve the existing less overpartitioned control.
            if (first.gemm.scale_layout=='mma128'
                and first.quant_a.transposed_tile_rows==64
                and first.quant_a.transposed_tile_k==64
                and len(balanced)>1
                and balanced[1].dw.gemm.scale_layout=='mma64x128'):
                alt=balanced[1]
            else:
                alt=next((c for c in balanced[1:] if c.dw.gemm==first.gemm
                          and c.dw.split_reduction<first.split_reduction),None)
            if alt is not None:
                complete=replace(alt,dx=dx)
                if complete.implementation_rejection(problem) is None:
                    seeds.insert(2,complete)
    return seeds+balanced


def backward_search_space(problem, axes):
    """Extend declared coordinates with shape-derived chunks and compound moves."""
    from .kernels.mxfp8_bwd import DEFAULT_FUSED_MXFP8_BWD_CONFIG
    from .bwd_autotune import bwd_config_to_dict
    result = dict(axes)
    def unique(values):
        result=[]
        for value in values:
            if value not in result:result.append(value)
        return tuple(result)
    for name, length, p in (('dx',problem.n,MXFP8Problem(problem.m,problem.k,problem.n)),
                            ('dw',problem.m,MXFP8Problem(problem.n,problem.k,problem.m))):
        backend_key=f'{name}_backend'
        if backend_key in result and any(v.get(name,{}).get('backend')=='decomposed' for v in result[backend_key]):
            leg=decomposed_leg(getattr(DEFAULT_FUSED_MXFP8_BWD_CONFIG,name),p)
            payload=bwd_config_to_dict(replace(DEFAULT_FUSED_MXFP8_BWD_CONFIG,**{name:leg}))[name]
            payload['quant_b']=dict(payload['quant_a'])
            result[backend_key]=unique((*result[backend_key], {name:payload}))
            native=native_decomposed_leg(getattr(DEFAULT_FUSED_MXFP8_BWD_CONFIG,name),p)
            if native is not None:
                payload=bwd_config_to_dict(replace(DEFAULT_FUSED_MXFP8_BWD_CONFIG,**{name:native}))[name]
                result[backend_key]=unique((*result[backend_key], {name:payload}))
        reduction_key=f'{name}_reduction'
        if reduction_key in result and any(v.get(name,{}).get('reduction')=='split_fp32_workspace' for v in result[reduction_key]):
            moves=[]
            for parts in (2,4,8,16,32):
                for alignment in (128,256,512):
                    tile=reduction_chunk(length,parts,alignment)
                    if (parts-1)*tile>=length:
                        continue
                    moves.append({name:dict(reduction='split_fp32_workspace',split_reduction=parts,
                        reduction_tile=tile,workspace_epilogue='serial',
                        fused=dict(epilogue='direct',epilogue_stages=1,store_vec=1),
                        gemm=dict(epilogue='direct',epilogue_stages=1,store_vec=1,tiles_per_cta=1))})
            result[reduction_key]=unique((*result[reduction_key],*moves))
    if ('dw_backend' in result and 'dw_reduction' in result
            and any(v.get('dw',{}).get('backend')=='decomposed' for v in result['dw_backend'])
            and any(v.get('dw',{}).get('reduction')=='split_fp32_workspace' for v in result['dw_reduction'])):
        moves=[]
        for c in balanced_dw_candidates(problem,DEFAULT_FUSED_MXFP8_BWD_CONFIG):
            payload=bwd_config_to_dict(c)
            # These compound moves change transport/scheduling, not the user's
            # quantization arithmetic, amax policy or scale-rounding contract.
            for qname in ('quant_a','quant_b'):
                q=payload['dw'][qname] or dict(payload['dw']['quant_a'])
                for numeric in ('quant_math','quant_amax','scale_rounding'):
                    q.pop(numeric,None)
                payload['dw'][qname]=q
            payload.pop('dx')
            moves.append(payload)
        if moves:
            result['dw_balanced']=unique(moves)
    return result


def active_backward_dict(config):
    """Deduplicate only fields proven not to execute; keep full serialization."""
    from dataclasses import asdict
    result=asdict(config.normalized())
    for name in ('dx','dw'):
        leg=result[name]
        if leg['backend']=='cublas_bf16':
            result[name]={field:leg[field] for field in ('backend','a_orientation','b_orientation')}
            continue
        if leg['split_partition']=='uniform':
            leg.pop('split_partition')
        inactive=('quant_a','quant_b','quant_launches','gemm') if leg['backend']=='fused' else ('fused',)
        for key in inactive:
            leg.pop(key,None)
        if config.quant_schedule=="vector_quad":
            # The vector packer has fixed launch geometry and native scales.
            for key in ("quant_a","quant_b","quant_launches"):
                leg.pop(key,None)
        if leg['reduction']=='full_fp32':
            for key in ('reduction_threads','reduction_vector','reduction_waves'):
                leg.pop(key,None)
    return result


def backward_coverage(configs, problem):
    """Observed structural geometry, not an occupancy or utilization claim."""
    result={name:[] for name in ('dx','dw')}
    for config in configs:
        for name,m,n in (('dx',problem.m,problem.k),('dw',problem.n,problem.k)):
            leg=getattr(config,name)
            if leg.backend=='cublas_bf16':
                row=dict(backend=leg.backend,reduction=leg.reduction)
                if row not in result[name]:result[name].append(row)
                continue
            tile=leg.fused if leg.backend=='fused' else leg.gemm
            row=dict(backend=leg.backend,reduction=leg.reduction,parts=leg.split_reduction,
                split_partition=leg.split_partition,
                tile_m=tile.tile_m,tile_n=tile.tile_n,
                grid_ctas=((m+tile.tile_m-1)//tile.tile_m)*((n+tile.tile_n-1)//tile.tile_n)*leg.split_reduction)
            if row not in result[name]:result[name].append(row)
    return result
