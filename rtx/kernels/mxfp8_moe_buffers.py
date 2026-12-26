"""Canonical byte-scale launch ABI for compiler-owned MoE buffers.

Inductor 2.13 rejects E8M0 tensors while decomposing auto-functionalized
mutations. Torch-visible scale storage therefore stays UINT8 everywhere.
These CuTe host adapters reinterpret pointers, not values, before calling the
same numerical kernels. They add no launch, data copy or Torch dtype alias.
"""
from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float8E8M0FNU, Uint8


@cute.jit
def _e8(value):
    return cute.make_tensor(cute.recast_ptr(value.iterator,dtype=Float8E8M0FNU),value.layout)


class ByteQuantPortfolio:
    def __init__(self,inner):self.inner=inner

    @cute.jit
    def __call__(self,anchor,sources,quantized,scales,stream):
        typed=[]
        for i in cutlass.range_constexpr(len(scales)):
            typed.append(_e8(scales[i]))
        self.inner(anchor,sources,quantized,tuple(typed),stream)


class BytePackedGemm:
    def __init__(self,inner):self.inner=inner

    @cute.jit
    def __call__(self,qx,qw,sx,sw,out,aux,stream,active_capacity=None):
        # GLU's existing auxiliary ABI already stores raw scale bytes.
        if cutlass.const_expr(active_capacity is None):
            self.inner(qx,qw,_e8(sx),_e8(sw),out,aux,stream)
        else:
            self.inner(qx,qw,_e8(sx),_e8(sw),out,aux,stream,active_capacity)


class ByteLegacyLinear:
    """Legacy packed-hidden GEMM: scale bytes stay canonical in Torch."""
    def __init__(self,inner):self.inner=inner

    @cute.jit
    def __call__(self,x,weight,out,aux0,aux1,aux2,aux3,stream):
        self.inner(x,weight,out,_e8(aux0),_e8(aux1),_e8(aux2),_e8(aux3),stream)


class ByteJointRecompute:
    def __init__(self,inner,active=False):self.inner,self.active=inner,active

    @cute.jit
    def __call__(self,qx,qw,sx,sw,dh,aux,stream):
        # Only scale slots change their logical pointer type. FP32 activation,
        # BF16 derivative and both independently quantized axes are unchanged.
        typed=(aux[0],aux[1],_e8(aux[2]),aux[3],_e8(aux[4]),
               aux[5],_e8(aux[6]),aux[7],_e8(aux[8]))
        if cutlass.const_expr(self.active):
            self.inner(qx,qw,_e8(sx),_e8(sw),dh,typed,stream,aux[9])
        else:
            self.inner(qx,qw,_e8(sx),_e8(sw),dh,typed,stream)


class ByteHiddenDequant:
    def __init__(self,inner):self.inner=inner

    @cute.jit
    def __call__(self,data,scales,out,stream):
        self.inner(data,_e8(scales),out,stream)


class BytePackedGather:
    def __init__(self,inner):self.inner=inner

    @cute.jit
    def __call__(self,global_q,global_sf,x,ids,inverse,out,out_sf,gathered,stream,active_capacity=None):
        self.inner(global_q,_e8(global_sf),x,ids,inverse,out,_e8(out_sf),gathered,stream,active_capacity)


def _fake(dtype,rows,cols,alignment=16):
    return cute.runtime.make_fake_tensor(dtype,(rows,cols),stride=(cols,1),assumed_align=alignment)


@lru_cache(maxsize=128)
def compile_batched_bf16_dw(experts, rows, cols, tokens):
    from .._cublas_dw import CublasBF16DW
    from .mxfp8 import MXFP8Problem
    return CublasBF16DW(MXFP8Problem(rows, cols, tokens), batches=experts)


@lru_cache(maxsize=128)
def compile_expert_quant(experts,specs,config,transpose_mode='staged',grid_mode='operand',warp_tokens=8,warp_raster='features'):
    from .mxfp8_moe_prepared import compile_expert_quant as original
    return original(experts,specs,config,transpose_mode,grid_mode,warp_tokens,warp_raster,_byte_scales=True)


@lru_cache(maxsize=128)
def compile_expert_packed_gemm(experts,problem,config,kind='linear',transport='tma',split=1,
                              active_m_alignment=0,active_k=False,glu_engine='legacy',save_gu='',situ=False):
    from .mxfp8_moe_prepared import compile_expert_packed_gemm as original
    return original(experts,problem,config,kind,transport,_byte_scales=True,split=split,
                    active_m_alignment=active_m_alignment,active_k=active_k,glu_engine=glu_engine,save_gu=save_gu,situ=situ)


@lru_cache(maxsize=128)
def compile_grouped_linear(experts,problem,config,a_orientation='row',b_orientation='row',prequant=False):
    from .mxfp8_moe import compile_grouped_linear as original
    # Fully dynamic BF16 inputs carry no external scale storage. Preserve
    # their original launch ABI exactly; only packed hidden A needs recasting.
    return original(experts,problem,config,a_orientation,b_orientation,prequant,_byte_scales=prequant)


@lru_cache(maxsize=128)
def compile_expert_joint_recompute(experts,problem,config,quant,engine='legacy',active_m_alignment=0,gradient_warps=3):
    from .mxfp8_moe_prepared import compile_expert_joint_recompute as original
    return original(experts,problem,config,quant,_byte_scales=True,engine=engine,
                    active_m_alignment=active_m_alignment,gradient_warps=gradient_warps)


@lru_cache(maxsize=128)
def compile_dequant_hidden(m,h):
    from .mxfp8_mlp import DequantizeHidden
    width=(h+31)//32*32
    stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    from ._expert_cache import compile_static
    return compile_static(("expert_dequant_hidden",m,h),ByteHiddenDequant(DequantizeHidden()),_fake(Float8E4M3FN,m,width),
                        _fake(Uint8,m,width//32),_fake(BFloat16,m,h),stream,
                        options='--enable-tvm-ffi --opt-level 3')


@lru_cache(maxsize=64)
def compile_native_hidden_scales(e,rows,k,threads=128):
    from .mxfp8_moe_prepared import NativeHiddenScales
    fake=cute.runtime.make_fake_tensor(Uint8,(e*rows*k//32,),stride=(1,),assumed_align=16)
    stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(NativeHiddenScales(e,rows,k,threads),fake,fake,stream,
                        options='--enable-tvm-ffi --opt-level 3')


@lru_cache(maxsize=128)
def compile_packed_input_gather(n,d,e,c,k,storage_c,threads=128,scale_layout='row_major',
                                copy_bf16=False,emit_index=False,active_m_alignment=0,row_tile_m=1,
                                map_tile_ks=(),full_map=False):
    from .mxfp8_moe_input import compile_packed_input_gather as original
    return original(n,d,e,c,k,storage_c,threads,scale_layout,copy_bf16,emit_index,
                    active_m_alignment,row_tile_m,map_tile_ks,full_map,_byte_scales=True)


class ByteSavedDerivative:
    def __init__(self, inner):
        self.inner = inner

    @cute.jit
    def __call__(self, qx, qw, sx, sw, dh, aux, stream):
        typed = (aux[0], aux[1], _e8(aux[2]), aux[3], _e8(aux[4]))
        self.inner(qx, qw, _e8(sx), _e8(sw), dh, typed, stream)


@lru_cache(maxsize=128)
def compile_saved_derivative(experts, problem, config, quant, reuse):
    from ..configs.moe import joint_recompute_rejection
    from .mxfp8_moe_recompute_split import SavedProductDerivative
    why = joint_recompute_rejection(problem, config, 'operand_reuse' if reuse else 'legacy')
    if why:
        raise ValueError(why)
    kernel = SavedProductDerivative(problem, config, 'silu', 'bf16')
    kernel.reuse_operand = reuse
    kernel.single_stage_recompute_handoff = True
    kernel.gradient_threads = config.num_threads
    kernel.gradient_quant_policy = (quant.quant_math, quant.quant_amax)
    kernel.gradient_transpose_quant_policy = kernel.gradient_quant_policy
    kernel.glu_scratch_elems = 0 if reuse else config.tile_m * config.tile_n // 2
    kernel.batch_count = experts
    m, n, k = problem.m, problem.n, problem.k
    kernel.batch_output_shape = (m, n // 2)
    qx = _fake(Float8E4M3FN, experts * m, k)
    qw = _fake(Float8E4M3FN, experts * n, k)
    sx = _fake(Uint8, experts * m, k // 32)
    sw = _fake(Uint8, experts * n, k // 32)
    dh = _fake(BFloat16, experts * m, n // 2)
    aux = (dh, _fake(Float8E4M3FN, experts*m, n), _fake(Uint8, experts*m, n//32),
           _fake(Float8E4M3FN, experts*n, m), _fake(Uint8, experts*n, m//32))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(ByteSavedDerivative(kernel), qx, qw, sx, sw, dh, aux, stream,
        options='--enable-tvm-ffi --opt-level 3 '
        f"--ptxas-options '-O3 --maxrregcount={config.maxrregcount}'")
