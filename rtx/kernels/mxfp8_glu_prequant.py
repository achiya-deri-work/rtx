"""Quantize-once operand reuse with the same fused on-chip GLU epilogue."""
from functools import lru_cache

import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float8E8M0FNU, Uint8

from .mxfp8_gemm import MXFP8GemmKernel
from .mxfp8_glu import MXFP8GLUKernel
from .mxfp8_fwd import MXFP8LinearFwdKernel


class MXFP8PrequantGLUKernel(MXFP8GemmKernel):
    _pack_state = MXFP8GLUKernel._pack_state
    _glu_epilogue = MXFP8GLUKernel._glu_epilogue
    _scratch = MXFP8GLUKernel._scratch
    _activate = MXFP8GLUKernel._activate
    _product = MXFP8GLUKernel._product
    _sigmoid = MXFP8GLUKernel._sigmoid
    _warp_amax = MXFP8LinearFwdKernel._warp_amax
    _scale_from_amax = MXFP8LinearFwdKernel._scale_from_amax

    def __init__(self, problem, config, activation, output_format):
        if config.epilogue != "direct":
            raise ValueError("prequant GLU requires direct output")
        super().__init__(problem,config)
        self.glu = True
        self.reuse_glu_scratch = False
        self.warp_quant = False
        self.glu_tma_store = config.glu_store == "tma"
        self.glu_store_stages = config.glu_store_stages
        self.glu_interleaved_operands = True
        self.activation = activation
        self.output_format = output_format
        self.register_epilogue = config.glu_epilogue == "registers"
        self.glu_scratch_elems = config.tile_m * config.tile_n
        if self.register_epilogue:
            self.glu_scratch_elems = 0 if output_format == "bf16" else self.glu_scratch_elems//2


@lru_cache(maxsize=128)
def compile_prequant_glu(problem, config, activation="silu", output_format="bf16", *, _byte_scales=False, save_gu=False):
    if config.mma_schedule == "pingpong":
        if save_gu:
            raise ValueError("ping-pong requires recomputed gate/up preactivations")
        from .pingpong_glu import PingPongGLU
        kernel = PingPongGLU(problem,config,activation,output_format)
    else:
        kernel = MXFP8PrequantGLUKernel(problem,config,activation,output_format)
    kernel.save_gu = bool(save_gu)
    kernel.pack_gu = save_gu == "mxfp8"
    if kernel.pack_gu:
        kernel.glu_scratch_elems = max(kernel.glu_scratch_elems, config.tile_m*config.tile_n//2)
    scale_dtype = Uint8 if _byte_scales else Float8E8M0FNU
    if _byte_scales:
        from ._mxfp8_byte_scales import ByteGemm
        kernel = ByteGemm(kernel)
    def fake(dtype,rows,cols):
        return cute.runtime.make_fake_tensor(dtype,(rows,cols),stride=(cols,1),assumed_align=16)
    qx,qw = fake(Float8E4M3FN,problem.m,problem.k),fake(Float8E4M3FN,problem.n,problem.k)
    def scales(rows,layout):
        if layout == "row_major":
            return fake(scale_dtype,rows,problem.k//32)
        tile_rows = 64 if layout == "mma64" else 128
        return cute.runtime.make_fake_tensor(scale_dtype,(rows//tile_rows,problem.k//128,512),
                                             stride=(problem.k//128*512,512,1),assumed_align=16)
    sx = scales(problem.m,"mma64" if config.scale_layout=="mma64x128" else config.scale_layout)
    sw = scales(problem.n,"mma128" if config.scale_layout=="mma64x128" else config.scale_layout)
    h = problem.n//2
    width = h if output_format == "bf16" else (h+31)//32*32
    out = fake(BFloat16 if output_format=="bf16" else Float8E4M3FN,problem.m,width)
    aux = out if output_format=="bf16" else fake(Uint8,problem.m,width//32)
    if save_gu == "mxfp8":
        g = (h + 31) // 32
        aux = (aux, (fake(Float8E4M3FN,2*problem.m,32*g), fake(Uint8,2*problem.m,g)))
    elif save_gu:
        aux = (aux, fake(BFloat16,problem.m,problem.n))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    from ._expert_cache import compile_static
    signature = (
        'compile_prequant_glu', problem, config, activation, output_format, _byte_scales,
        save_gu
    )
    return compile_static(signature, kernel,qx,qw,sx,sw,out,aux,stream,
                        capacity_default=isinstance(kernel, MXFP8GemmKernel),
                        options="--enable-tvm-ffi --opt-level 3 "
                        f"--ptxas-options '-O3 --maxrregcount={config.maxrregcount}'")


def build_prequant_glu_runner(x,weight,out,scales,config,activation,output_format,*,bind_inputs=True,
                             derivative=False,emit_hidden=False,separate_hidden=False,save_gu=False,
                             emit_gradient_quant=False,emit_hidden_quant=False,
                             gradient_quant_policy=('fp32','fp32'),hidden_quant_policy=('fp32','fp32'),
                             emit_gradient_transpose_quant=False,gradient_transpose_quant_policy=('fp32','fp32'),
                             native_dx=False,native_dw=False):
    if (emit_gradient_quant or emit_hidden_quant or emit_gradient_transpose_quant) and not derivative:
        raise ValueError('output quantization requires derivative recomputation')
    if separate_hidden and not (derivative and emit_hidden):
        raise ValueError('separate hidden storage requires joint derivative recomputation')
    import torch
    from .mxfp8 import MXFP8Problem
    from .mxfp8_quant import compile_mxfp8_quant, compile_mxfp8_dual_quant
    m,k = x.shape
    n = weight.shape[0]
    storage_k = (k+31)//32*32
    rejection = config.rejection(MXFP8Problem(m,n,k),output_format)
    if rejection:
        raise ValueError(rejection)
    qx = torch.empty(m,storage_k,device=x.device,dtype=torch.float8_e4m3fn)
    qw = torch.empty(n,storage_k,device=x.device,dtype=torch.float8_e4m3fn)
    def allocate_scales(rows,layout):
        shape = (rows,storage_k//32) if layout=="row_major" else (rows//(64 if layout=="mma64" else 128),k//128,512)
        return torch.empty(shape,device=x.device,dtype=torch.float8_e8m0fnu)
    wconfig = config.resolved_weight_quant()
    sx = allocate_scales(m,config.quant.scale_layout)
    sw = allocate_scales(n,wconfig.scale_layout)
    if config.quant_launches == "dual":
        quant_dual = compile_mxfp8_dual_quant(m,n,k,config.quant,wconfig.scale_layout,interleave_weight=True)
    else:
        quant_x = compile_mxfp8_quant(m,k,config.quant)
        quant_w = compile_mxfp8_quant(n,k,wconfig,interleave_rows=True)
    if derivative:
        from .mxfp8_mlp import compile_prequant_glu_derivative
        gemm = compile_prequant_glu_derivative(MXFP8Problem(m,n,storage_k),config.gemm,activation,emit_hidden,separate_hidden,emit_gradient_quant,emit_hidden_quant,
                                             gradient_quant_policy,hidden_quant_policy,
                                             emit_gradient_transpose_quant,gradient_transpose_quant_policy,native_dx,native_dw)
    else:
        gemm = compile_prequant_glu(MXFP8Problem(m,n,storage_k),config.gemm,activation,output_format,save_gu=save_gu)
    def run(runtime_x,runtime_weight,runtime_out,runtime_scales):
        if config.quant_launches == "dual":
            quant_dual(runtime_x,runtime_weight,qx,qw,sx,sw)
        else:
            quant_x(runtime_x,qx,sx)
            quant_w(runtime_weight,qw,sw)
        aux = runtime_out if output_format=="bf16" and not derivative and not save_gu else runtime_scales
        gemm(qx,qw,sx,sw,runtime_out,aux)
    from .._managed import guard_submission
    run=guard_submission(run)
    run.__rtx_resources__ = (qx,qw,sx,sw)
    if bind_inputs:
        bound = lambda:run(x,weight,out,scales)
        bound.__rtx_resources__ = run.__rtx_resources__
        return bound
    return run
