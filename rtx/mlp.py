"""MXFP8 GLU MLP with selectable execution families and optional saved products.

Experimental qualification is tracked in docs/mxfp8_mlp.md. This module owns
first-order autograd for the complete GLU and down projection.
"""
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache
import json

import torch

from .configs.glu import MXFP8GLUConfig, normalize_glu_config, glu_config_from_dict
from .configs.glu import MXFP8GLUPrequantConfig, MXFP8GLUGemmConfig, prequant_glu_config_from_dict
from .kernels.mxfp8 import MXFP8Problem, MXFP8FwdConfig, normalize_fwd_config
from .kernels.mxfp8_bwd import MXFP8BwdConfig
from .configs.mxfp8 import MXFP8QuantConfig,MXFP8GemmConfig


@dataclass(frozen=True)
class MXFP8MLPConfig:
    """Independent forward/backward policies for the recomputed MLP.

    ``None`` backward policies select the existing shape-aware MXFP8 defaults.
    ``down_backend`` chooses on-chip or producer-quantized down weights.
    ``recompute`` independently configures the optional packed backward GEMM.
    ``joint_output_storage='separate'`` gives prequantized joint recomputation
    independently owned derivative/hidden buffers. It can reduce startup peak;
    it is not guaranteed to reduce steady-state peak or latency. ``'packed'``
    remains default. This field is inactive for on-chip or two-pass recompute.
    ``gradient_quantization='recompute'`` is an opt-in joint prequant exchange
    path: emit the BF16-rounded gate gradient directly into the dX runner's
    existing FP8 scratch. Requires separate hidden storage, no backward overlap,
    H divisible by 32, and serial dX-first row-major quantization with either
    (FP32, FP32 amax) or (BF16x2, BF16-bits amax). dW keeps
    independent transpose-axis quantization. Used when both X and gate-weight
    gradients are requested; partial requests use the original paths. Cold peak
    may increase even when warmed residency does not. Default is ``'separate'``.
    ``gradient_quantization='recompute_both'`` also independently quantizes the
    BF16-rounded derivative along tokens into gate-dW scratch. It requires
    recomputed hidden, M divisible by 32, disjoint gate operands and separate
    row-major gate-dW quantizers with matching arithmetic/rounding. The full
    all-gradient path neither allocates nor writes a BF16 derivative tensor;
    partial requests retain the original paths. Shared-memory layout, tiles,
    scale ownership and buffering remain autotuner choices, not fixed winners.
    ``hidden_quantization='recompute'`` additionally emits independently
    leading-axis-quantized hidden values into down-dW scratch, skipping the
    BF16 hidden output. Requires the gradient-recompute path, M divisible by
    32, FP32 hidden decode and matching separate row-major down-dW quantizers.
    It is used only when all gradients are requested; partial masks retain
    the existing paths. Default remains ``'separate'``; qualify complete memory
    and latency costs for the deployment shape before adopting either option.
    ``gate_up.glu_silu_math`` is the SiLU numerical policy for every forward
    and recompute backend; subordinate prequant configurations cannot change it.
    The cooperative forward adds a counter-initialization CUDA memset and is
    experimental. All quantized operands are transient, never cached weights.
    With MXFP8 saved products, ``saved_reblock=True`` prepares down dW directly
    from the packed product when both operands use compatible FP32 quantizers.
    For that path, ``saved_reblock_warps`` selects the shared-memory transpose
    (0) or the register transpose (4 or 8 warps per CTA) on aligned inputs.
    ``saved_gate_quant=True`` additionally packs the two orientations of the
    BF16-rounded derivative in shared memory for compatible split schedules.
    Other schedules and partial gradients retain the ordinary decoder.
    Use ``MXFP8MLP.autotune_`` outside compilation to search legal combinations.
    """
    gate_up: MXFP8GLUConfig = field(default_factory=lambda: normalize_glu_config(
        tile_m=64,quant_vec=4,quant_load_bits=16,glu_epilogue="registers",glu_quant_vec=4))
    down: MXFP8FwdConfig = field(default_factory=lambda: normalize_fwd_config(
        tile_m=64,quant_vec=4,quant_load_bits=16))
    gate_backward: MXFP8BwdConfig | None = None
    down_backward: MXFP8BwdConfig | None = None
    backward_recompute: str = "joint"
    joint_output_storage: str = "packed"
    gradient_quantization: str = "separate"
    hidden_quantization: str = "separate"
    backward_overlap: bool = False
    gate_backend: str = "onchip"
    cooperative_ctas_per_sm: float = 1.0
    gate_prequant: MXFP8GLUPrequantConfig = field(default_factory=lambda: MXFP8GLUPrequantConfig(
        quant=MXFP8QuantConfig(quant_vec=8,load_bits=128,quant_store_bits=32),
        gemm=MXFP8GLUGemmConfig(tile_m=64,atom_layout_m=2,stages=2,persistent_waves=1,
                              glu_epilogue="registers",glu_quant_vec=4)))
    recompute_backend: str = "onchip"
    recompute: MXFP8GLUPrequantConfig = field(default_factory=lambda: MXFP8GLUPrequantConfig(
        quant=MXFP8QuantConfig(quant_vec=8,load_bits=128,quant_store_bits=32),
        gemm=MXFP8GLUGemmConfig(tile_m=64,atom_layout_m=2,stages=2,
                              glu_epilogue="registers",glu_quant_vec=4)))
    down_backend: str = "onchip"
    down_quant: MXFP8QuantConfig = field(default_factory=lambda: MXFP8QuantConfig(
        quant_vec=8,load_bits=128,quant_store_bits=32))
    down_gemm: MXFP8GemmConfig = field(default_factory=lambda: MXFP8GemmConfig(
        epilogue="direct",store_vec=1))

    # With saved native MXFP8 products, fuse decode into the two dW quantizers.
    saved_reblock: bool = False
    saved_gate_quant: bool = False
    saved_reblock_warps: int = 0
    saved_vector_pack: str = "none"

    def __post_init__(self):
        if type(self.saved_reblock) is not bool:
            raise TypeError("saved_reblock must be a bool")
        if type(self.saved_reblock_warps) is not int or self.saved_reblock_warps not in (0, 4, 8):
            raise ValueError("saved_reblock_warps must be 0, 4 or 8")
        if self.saved_vector_pack not in ("none", "gate", "both"):
            raise ValueError("saved_vector_pack must be none, gate or both")
        if type(self.saved_gate_quant) is not bool:
            raise TypeError("saved_gate_quant must be a bool")
        if not isinstance(self.gate_up,MXFP8GLUConfig) or not isinstance(self.down,MXFP8FwdConfig):
            raise TypeError("gate_up/down must be MXFP8GLUConfig/MXFP8FwdConfig")
        if any(c is not None and not isinstance(c,MXFP8BwdConfig)
               for c in (self.gate_backward,self.down_backward)):
            raise TypeError("backward policies must be MXFP8BwdConfig or None")
        if self.backward_recompute not in ("joint","two_pass"):
            raise ValueError("backward_recompute must be joint or two_pass")
        if self.joint_output_storage not in ("packed","separate"):
            raise ValueError('joint_output_storage must be packed or separate')
        if self.gradient_quantization not in ('separate','recompute','recompute_both'):
            raise ValueError('gradient_quantization must be separate, recompute or recompute_both')
        if self.hidden_quantization not in ('separate','recompute'):
            raise ValueError('hidden_quantization must be separate or recompute')
        if not isinstance(self.backward_overlap,bool):
            raise TypeError("backward_overlap must be a bool")
        if self.gate_backend not in ("onchip","cooperative_prequant","prequant"):
            raise ValueError("gate_backend must be onchip, cooperative_prequant, or prequant")
        if self.cooperative_ctas_per_sm not in (.25,.5,1.,2.):
            raise ValueError("cooperative_ctas_per_sm must be .25, .5, 1 or 2")
        if not isinstance(self.gate_prequant,MXFP8GLUPrequantConfig):
            raise TypeError("gate_prequant must be MXFP8GLUPrequantConfig")
        if self.recompute_backend not in ("onchip","prequant"):
            raise ValueError("recompute_backend must be onchip or prequant")
        if not isinstance(self.recompute,MXFP8GLUPrequantConfig):
            raise TypeError("recompute must be MXFP8GLUPrequantConfig")
        if self.down_backend not in ("onchip","producer_quantized","prequant"):
            raise ValueError("down_backend must be onchip, producer_quantized, or prequant")
        if not isinstance(self.down_quant,MXFP8QuantConfig) or not isinstance(self.down_gemm,MXFP8GemmConfig):
            raise TypeError("down_quant/down_gemm must be quantizer/GEMM configurations")

    def to_dict(self):
        """Return a revisioned JSON-serializable policy, without tensor state."""
        value=asdict(self)
        if not self.saved_reblock:
            value.pop("saved_reblock")
        if not self.saved_reblock_warps:
            value.pop("saved_reblock_warps")
        if self.saved_vector_pack == "none":
            value.pop("saved_vector_pack")
        if not self.saved_gate_quant:
            value.pop("saved_gate_quant")
        if self.joint_output_storage=='packed':
            value.pop('joint_output_storage')
        if self.gradient_quantization=='separate':
            value.pop('gradient_quantization')
        if self.hidden_quantization=='separate':
            value.pop('hidden_quantization')
        for name in ('gate_backward','down_backward'):
            if value[name] is not None and value[name].get('operand_storage')=='separate':
                del value[name]['operand_storage']
        return {"revision":MLP_CONFIG_REVISION,**value}

    @classmethod
    def from_dict(cls,values):
        """Restore an explicitly selected policy; reject stale schema revisions."""
        if not isinstance(values,dict):
            raise TypeError("configuration must be a dictionary")
        return _parse(json.dumps(values,sort_keys=True))

    def to_json(self):
        """Serialize a policy (not weights or a device-portable performance guarantee)."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text):
        """Restore a policy serialized by :meth:`to_json`."""
        return cls.from_dict(json.loads(text))


DEFAULT_MLP_CONFIG = MXFP8MLPConfig()
MLP_CONFIG_REVISION = 9


@torch.compiler.assume_constant_result
def _config_key(config):
    if not isinstance(config,MXFP8MLPConfig):
        raise TypeError("config must be MXFP8MLPConfig")
    return json.dumps(config.to_dict(),sort_keys=True)


@lru_cache(maxsize=128)
def _parse(key):
    from .bwd_autotune import bwd_config_from_dict
    v=json.loads(key)
    if v.get("revision") != MLP_CONFIG_REVISION:
        raise ValueError("unsupported MXFP8 MLP configuration revision")
    unknown=set(v)-{"revision",*(f.name for f in fields(MXFP8MLPConfig))}
    if unknown:
        raise ValueError(f"unknown MXFP8 MLP configuration fields: {sorted(unknown)}")
    missing={"gate_up","down","gate_backward","down_backward"}-set(v)
    if missing:
        raise ValueError(f"missing MXFP8 MLP configuration fields: {sorted(missing)}")
    return MXFP8MLPConfig(
        gate_up=glu_config_from_dict(v["gate_up"]),down=MXFP8FwdConfig(**v["down"]),
        gate_backward=None if v["gate_backward"] is None else bwd_config_from_dict(v["gate_backward"]),
        down_backward=None if v["down_backward"] is None else bwd_config_from_dict(v["down_backward"]),
        saved_reblock=v.get("saved_reblock",False),
        saved_reblock_warps=v.get("saved_reblock_warps",0),
        saved_vector_pack=v.get("saved_vector_pack","none"),
        saved_gate_quant=v.get("saved_gate_quant",False),
        down_backend=v.get("down_backend","onchip"),
        backward_overlap=v.get("backward_overlap",False),
        joint_output_storage=v.get('joint_output_storage','packed'),
        gradient_quantization=v.get('gradient_quantization','separate'),
        hidden_quantization=v.get('hidden_quantization','separate'),
        gate_backend=v.get("gate_backend","onchip"),
        cooperative_ctas_per_sm=v.get("cooperative_ctas_per_sm",1.),
        gate_prequant=prequant_glu_config_from_dict(v["gate_prequant"]) if "gate_prequant" in v else MXFP8MLPConfig().gate_prequant,
        recompute_backend=v.get("recompute_backend","onchip"),
        recompute=prequant_glu_config_from_dict(v["recompute"]) if "recompute" in v else MXFP8MLPConfig().recompute,
        down_quant=MXFP8QuantConfig(**v["down_quant"]) if "down_quant" in v else MXFP8MLPConfig().down_quant,
        down_gemm=MXFP8GemmConfig(**v["down_gemm"]) if "down_gemm" in v else MXFP8MLPConfig().down_gemm,
        backward_recompute=v.get("backward_recompute","two_pass"))


def _validate(x,gate_up,down,activation):
    from .glu import _validate as validate_glu
    validate_glu(x,gate_up,activation,"mxfp8")
    if down.ndim != 2 or down.shape[1] != gate_up.shape[0]//2 or down.shape[0] == 0:
        raise ValueError("down weight must have shape [out_features, hidden_features]")
    if down.device != x.device or down.dtype != torch.bfloat16 or not down.is_contiguous():
        raise ValueError("down weight must be contiguous BF16 on the input CUDA device")


@torch.compiler.assume_constant_result
def _resolved_policy(key):
    return _parse(key)


@torch.compiler.assume_constant_result
def _uses_prepared_forward(key):
    from ._mlp_forward import uses_prepared_forward
    return uses_prepared_forward(_parse(key))


def _static_mlp(x, gu, down, activation, key):
    """Run a known policy without hiding prepared forward scratch from AOT."""
    if _uses_prepared_forward(key):
        from ._mlp_forward import PreparedMLP
        return PreparedMLP.apply(x, gu, down, activation, key)
    return _mlp_op(x, gu, down, activation, key)


@torch.library.custom_op("rtx::mxfp8_mlp",mutates_args=(),device_types="cuda")
def _mlp_op(x:torch.Tensor,gate_up:torch.Tensor,down:torch.Tensor,
            activation:str,config_key:str)->torch.Tensor:
    _validate(x,gate_up,down,activation)
    y=torch.empty((*x.shape[:-1],down.shape[0]),dtype=torch.bfloat16,device=x.device)
    _run_forward(x,gate_up,down,activation,_parse(config_key),y)
    return y


def _run_forward(x,gate_up,down,activation,c,y,*,config_key=None,return_hidden=False):
    from ._mlp_forward import forward as prepared_forward, uses_prepared_forward
    if uses_prepared_forward(c):
        # Cold selection/private replay already know the runtime key here.
        # The launch-only contract is identical to the statically bound path.
        result=prepared_forward(x,gate_up,down,activation,config_key or _config_key(c),out=y,
                                return_hidden=return_hidden)
        return result[1:] if return_hidden else None
    _validate(x,gate_up,down,activation)
    from .runtime import validate_runtime_environment
    validate_runtime_environment()
    if torch.cuda.get_device_capability(x.device)[0] != 12:
        raise RuntimeError("MXFP8 MLP requires SM12x")
    from .kernels.mxfp8_glu import compile_mxfp8_glu
    from .kernels.mxfp8_mlp import compile_mixed_down
    m,k=x.numel()//x.shape[-1],x.shape[-1]
    h,o=gate_up.shape[0]//2,down.shape[0]
    width=(h+31)//32*32
    q=torch.empty((m,width),dtype=torch.float8_e4m3fn,device=x.device)
    s=torch.empty((m,width//32),dtype=torch.uint8,device=x.device)
    with torch.cuda.device(x.device):
        sf=s.view(torch.float8_e8m0fnu)
        if c.gate_backend == "cooperative_prequant":
            from .configs.glu import cooperative_glu_rejection
            reason=cooperative_glu_rejection(MXFP8Problem(m,2*h,k),c.gate_prequant.gemm)
            if reason:
                raise ValueError(reason)
            import math
            import cuda.bindings.driver as cuda
            from .kernels.mxfp8_glu_cooperative import compile_cooperative_glu
            from .kernels.mxfp8_gemm import compile_mxfp8_gemm
            if c.down_backend != "producer_quantized":
                raise ValueError("cooperative gate requires producer_quantized down")
            if c.gate_prequant.resolved_weight_quant()!=c.gate_prequant.quant or c.gate_prequant.quant_launches!="dual":
                raise ValueError("cooperative gate currently requires one shared X/weight quantizer policy")
            if c.gate_prequant.quant.scale_layout!="row_major" or c.down_quant.scale_layout!="row_major" or c.down_gemm.scale_layout!="row_major":
                raise ValueError("cooperative forward requires row-major scales")
            reason=c.gate_prequant.rejection(MXFP8Problem(m,2*h,k),"mxfp8")
            if reason:
                raise ValueError(reason)
            def empty(rows,cols,dtype):
                return torch.empty((rows,cols),device=x.device,dtype=dtype)
            qx,qgu=empty(m,k,torch.float8_e4m3fn),empty(2*h,k,torch.float8_e4m3fn)
            sx,sgu=empty(m,k//32,torch.float8_e8m0fnu),empty(2*h,k//32,torch.float8_e8m0fnu)
            qw,sw=empty(o,width,torch.float8_e4m3fn),empty(o,width//32,torch.float8_e8m0fnu)
            counter=empty(1,1,torch.int32)
            grid=math.ceil(torch.cuda.get_device_properties(x.device).multi_processor_count*c.cooperative_ctas_per_sm)
            first=compile_cooperative_glu(MXFP8Problem(m,2*h,k),replace(c.gate_prequant.gemm,glu_silu_math=c.gate_up.glu_silu_math),activation,
                                         c.gate_prequant.quant,o,c.down_quant,grid)
            second=compile_mxfp8_gemm(MXFP8Problem(m,o,width),c.down_gemm)
            status,=cuda.cuMemsetD32Async(counter.data_ptr(),0,1,torch.cuda.current_stream(x.device).cuda_stream)
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cooperative barrier initialization failed: {status}")
            first(qx,qgu,sx,sgu,q,(s,x.view(m,k),gate_up,down,qw,sw,counter))
            second(q,qw,sf,sw,y.view(m,o))
        elif c.down_backend == "producer_quantized":
            from .kernels.mxfp8_mlp import compile_glu_with_down_quant
            from .kernels.mxfp8_gemm import compile_mxfp8_gemm
            if c.down_gemm.scale_layout != "row_major":
                raise ValueError("producer-quantized down GEMM requires row-major scales")
            qw=torch.empty((o,width),dtype=torch.float8_e4m3fn,device=x.device)
            sw=torch.empty((o,width//32),dtype=torch.float8_e8m0fnu,device=x.device)
            first=compile_glu_with_down_quant(MXFP8Problem(m,2*h,k),c.gate_up,activation,o,c.down_quant)
            second=compile_mxfp8_gemm(MXFP8Problem(m,o,width),c.down_gemm)
            first(x.view(m,k),gate_up,q,s,down,qw,sw)
            second(q,qw,sf,sw,y.view(m,o))
        else:
            first=compile_mxfp8_glu(MXFP8Problem(m,2*h,k),c.gate_up,activation,"mxfp8")
            first(x.view(m,k),gate_up,q,s,s,s,s)
            second=compile_mixed_down(MXFP8Problem(m,o,h),c.down)
            second(q,down,y.view(m,o),sf,sf,sf,sf)
    if return_hidden:
        return q,s


@_mlp_op.register_fake
def _mlp_fake(x,gate_up,down,activation,config_key):
    _validate(x,gate_up,down,activation)
    return x.new_empty((*x.shape[:-1],down.shape[0]))


@torch.library.custom_op("rtx::mxfp8_mlp_dequant",mutates_args=(),device_types="cuda")
def _dequant_op(data:torch.Tensor,scales:torch.Tensor,hidden:int)->torch.Tensor:
    from .kernels.mxfp8_mlp import compile_dequant_hidden
    out=torch.empty((data.shape[0],hidden),dtype=torch.bfloat16,device=data.device)
    with torch.cuda.device(data.device):
        compile_dequant_hidden(data.shape[0],hidden)(data,scales.view(torch.float8_e8m0fnu),out)
    return out


@_dequant_op.register_fake
def _dequant_fake(data,scales,hidden):
    return data.new_empty((data.shape[0],hidden),dtype=torch.bfloat16)


@torch.library.custom_op("rtx::mxfp8_mlp_derivative",mutates_args=(),device_types="cuda")
def _derivative_op(x:torch.Tensor,weight:torch.Tensor,grad_h:torch.Tensor,
                   activation:str,config_key:str)->torch.Tensor:
    return _derivative_launch(x,weight,grad_h,activation,config_key)


def _derivative_launch(x,weight,grad_h,activation,config_key):
    """Allocate/launch internally without nesting another dispatcher boundary."""
    policy=_parse(config_key)
    joint=policy.backward_recompute=="joint"
    shape=(((2*x.shape[0]+7)//8)*8+x.shape[0],weight.shape[0]//2) if joint else (x.shape[0],weight.shape[0])
    out=torch.empty(shape,dtype=torch.bfloat16,device=x.device)
    _run_derivative(x,weight,grad_h,activation,policy,out)
    return out


def _run_derivative(x,weight,grad_h,activation,policy,out,hidden_out=None,gradient_out=None,hidden_quant_out=None,
                    hidden_quant_policy=None,gradient_transpose_out=None):
    with torch.cuda.device(x.device):
        if policy.recompute_backend == "prequant":
            from .kernels.mxfp8_glu_prequant import build_prequant_glu_runner
            recompute=replace(policy.recompute,gemm=replace(policy.recompute.gemm,glu_silu_math=policy.gate_up.glu_silu_math))
            aux=grad_h if hidden_out is None else (grad_h,hidden_out)
            if gradient_out is not None:
                aux=(aux,*gradient_out)
            if hidden_quant_out is not None:
                aux=(aux,*hidden_quant_out)
            if gradient_transpose_out is not None:
                aux=(aux,*gradient_transpose_out)
            gradient_policy=('fp32','fp32')
            hidden_policy=('fp32','fp32')
            gradient_transpose_policy=('fp32','fp32')
            if gradient_out is not None or hidden_quant_out is not None:
                from .fp8_bwd import _default_bwd_config
                if gradient_out is not None:
                    gate=policy.gate_backward or _default_bwd_config(MXFP8Problem(x.shape[0],weight.shape[0],x.shape[1]))
                    qa=gate.dx.quant_a
                    gradient_policy=(qa.quant_math,qa.quant_amax)
                if hidden_quant_out is not None:
                    if hidden_quant_policy is None:
                        raise ValueError('hidden quantization requires its resolved down dW policy')
                    hidden_policy=hidden_quant_policy
            if gradient_transpose_out is not None:
                gate=policy.gate_backward or _default_bwd_config(MXFP8Problem(x.shape[0],weight.shape[0],x.shape[1]))
                qa=gate.dw.quant_a
                gradient_transpose_policy=(qa.quant_math,qa.quant_amax)
            runner=build_prequant_glu_runner(x,weight,out,aux,recompute,
                        activation,"mxfp8",bind_inputs=False,derivative=True,
                        emit_hidden=policy.backward_recompute=="joint",
                        separate_hidden=hidden_out is not None,
                        emit_gradient_quant=gradient_out is not None,
                        emit_hidden_quant=hidden_quant_out is not None,
                        gradient_quant_policy=gradient_policy,hidden_quant_policy=hidden_policy,
                        emit_gradient_transpose_quant=gradient_transpose_out is not None,
                        gradient_transpose_quant_policy=gradient_transpose_policy,
                        native_dx=gradient_out is not None and gradient_out[1].ndim == 3,
                        native_dw=gradient_transpose_out is not None and gradient_transpose_out[1].ndim == 3)
            runner(x,weight,out,aux)
        else:
            from .kernels.mxfp8_mlp import compile_glu_derivative
            c=replace(policy.gate_up,glu_store="direct",glu_store_stages=1)
            fn=compile_glu_derivative(MXFP8Problem(x.shape[0],weight.shape[0],x.shape[1]),c,
                                     activation,policy.backward_recompute=="joint")
            fn(x,weight,out,grad_h,grad_h,grad_h,grad_h)


@_derivative_op.register_fake
def _derivative_fake(x,weight,grad_h,activation,config_key):
    shape=(((2*x.shape[0]+7)//8)*8+x.shape[0],weight.shape[0]//2) if _parse(config_key).backward_recompute=="joint" else (x.shape[0],weight.shape[0])
    return x.new_empty(shape)


def _separate_derivative_launch(x,weight,grad_h,activation,config_key):
    policy=_parse(config_key)
    if policy.recompute_backend!='prequant' or policy.backward_recompute!='joint':
        raise ValueError('separate derivative outputs require prequant joint recomputation')
    m,h=x.shape[0],weight.shape[0]//2
    dp=x.new_empty((2*m,h))
    hidden=x.new_empty((m,h))
    _run_derivative(x,weight,grad_h,activation,policy,dp,hidden)
    return dp,hidden


@torch.library.custom_op('rtx::mxfp8_mlp_separate_derivative',mutates_args=(),device_types='cuda')
def _separate_derivative_op(x:torch.Tensor,weight:torch.Tensor,grad_h:torch.Tensor,
                            activation:str,config_key:str)->tuple[torch.Tensor,torch.Tensor]:
    return _separate_derivative_launch(x,weight,grad_h,activation,config_key)


@_separate_derivative_op.register_fake
def _separate_derivative_fake(x,weight,grad_h,activation,config_key):
    return x.new_empty((2*x.shape[0],weight.shape[0]//2)),x.new_empty((x.shape[0],weight.shape[0]//2))


def _gradient_quant_rejection(policy,m,k,h):
    if policy.gradient_quantization=='separate':
        return None
    if (policy.recompute_backend!='prequant' or policy.backward_recompute!='joint'
            or policy.backward_overlap or policy.joint_output_storage!='separate'
            or policy.recompute.gemm.glu_grad_store!='exchange' or h%32):
        return 'recompute gradient quantization requires separate joint prequant exchange storage, H divisible by 32, and no backward overlap'
    from .fp8_bwd import _default_bwd_config
    gate=policy.gate_backward or _default_bwd_config(MXFP8Problem(m,2*h,k))
    qa=gate.dx.quant_a
    if (gate.quant_schedule!='per_matmul' or gate.stream_schedule!='single'
            or gate.execution_order!='dx_first' or gate.dx.backend!='decomposed'
            or gate.dx.quant_launches!='separate' or qa.scale_layout!='row_major'
            or (qa.quant_math,qa.quant_amax) not in (('fp32','fp32'),('bf16x2','bf16_bits'))
            or qa.scale_rounding!=policy.recompute.gemm.scale_rounding):
        return 'recompute gradient quantization requires serial dX-first separate row-major dX quantization with a supported (fp32/fp32 or bf16x2/bf16_bits) policy and matching rounding'
    if policy.gradient_quantization=='recompute_both':
        qa=gate.dw.quant_a
        if (policy.hidden_quantization!='recompute' or m%32
                or gate.operand_storage!='separate' or gate.dw.backend!='decomposed'
                or gate.dw.quant_launches!='separate' or qa.scale_layout!='row_major'
                or (qa.quant_math,qa.quant_amax) not in (('fp32','fp32'),('bf16x2','bf16_bits'))
                or qa.scale_rounding!=policy.recompute.gemm.scale_rounding):
            return 'both-orientation recompute quantization requires recomputed hidden, M divisible by 32 and disjoint separate row-major gate dW operands with matching numerical policy'
    return None


def _prepare_recomputed_gate_bwd(x,weight,grad_h,activation,config_key,gate_key):
    from .fp8_bwd import _resolve_bwd_runner,_MatmulRunner
    policy=_parse(config_key)
    m,k=x.shape;h=weight.shape[0]//2
    reason=_gradient_quant_rejection(policy,m,k,h)
    if reason:raise ValueError(reason)
    dp=x.new_empty((2*m,h))
    hidden=x.new_empty((m,h))
    # Borrow the stream-keyed runner's existing dX operand buffers. No extra
    # persistent FP8 allocation or externally visible scratch output is added.
    _,runner,dp2,xc,wc=_resolve_bwd_runner(dp.view(m,2*h),x,weight,gate_key)
    assert isinstance(runner.dx,_MatmulRunner) and runner.dx.quant_b is not None
    qa=runner.dx.quantized_a.view(2*m,h)
    sa=runner.dx.scales_a.view(2*m,h//32)
    _run_derivative(xc,wc,grad_h,activation,policy,dp,hidden,(qa,sa))
    return runner,dp2,xc,wc,hidden


def _consume_recomputed_gate_bwd(prepared,*,gradient_transpose_quantized=False):
    runner,dp2,xc,wc,hidden=prepared
    dx=torch.empty_like(xc);dw=torch.empty_like(wc)
    runner.dx.quant_b(wc,runner.dx.quantized_b,runner.dx.scales_b)
    runner.dx.matmul(dx)
    # dW still independently quantizes BF16 dP along the leading reduction
    # dimension. Serial operand reuse may overwrite dX scratch only now.
    if gradient_transpose_quantized:
        runner.dw.quant_b(xc,runner.dw.quantized_b,runner.dw.scales_b)
        runner.dw.matmul(dw)
    else:
        runner.dw(dp2,xc,dw)
    return dx,dw,hidden


def _hidden_quant_rejection(policy,m,k,h,o):
    if policy.hidden_quantization=='separate':return None
    if policy.gradient_quantization not in ('recompute','recompute_both'):
        return 'hidden recompute quantization requires recompute gradient quantization'
    reason=_gradient_quant_rejection(policy,m,k,h)
    if reason:return reason
    from .fp8_bwd import _default_bwd_config
    dc=policy.down_backward or _default_bwd_config(MXFP8Problem(m,o,h))
    qb=dc.dw.resolved_quant_b()
    if (m%32 or dc.dw.backend!='decomposed' or dc.dw.quant_launches!='separate'
            or qb.scale_layout!='row_major' or (qb.quant_math,qb.quant_amax) not in (('fp32','fp32'),('bf16x2','bf16_bits'))
            or qb.scale_rounding!=policy.recompute.gemm.scale_rounding
            or policy.recompute.gemm.glu_hidden_decode not in ('fp32','fp32_packed')):
        return 'hidden recompute quantization requires aligned separate row-major down dW with a supported (fp32/fp32 or bf16x2/bf16_bits) policy and matching rounding'
    return None


def _prepare_recomputed_all_bwd(x,weight,grad_h,dy,down,activation,config_key,gate_key,down_key):
    """Internal all-gradient proposal; no BF16 hidden allocation or retention."""
    from .fp8_bwd import _resolve_bwd_runner,_partial_bwd_runner_from_context,_MatmulRunner,_resolve_bwd_context,_bwd_runner_for_shape
    policy=_parse(config_key)
    m,k=x.shape;h=weight.shape[0]//2
    if policy.gradient_quantization not in ('recompute','recompute_both'):
        raise ValueError('all-gradient recompute requires recompute gradient quantization')
    reason=_gradient_quant_rejection(policy,m,k,h)
    if reason:raise ValueError(reason)
    down_context=_resolve_bwd_context(dy,grad_h,down,down_key)
    dc=down_context[2]
    qb=dc.dw.resolved_quant_b()
    if (m%32 or dc.dw.backend!='decomposed' or dc.dw.quant_launches!='separate'
            or qb.scale_layout!='row_major'
            or (qb.quant_math,qb.quant_amax) not in (('fp32','fp32'),('bf16x2','bf16_bits'))
            or qb.scale_rounding!=policy.recompute.gemm.scale_rounding
            or policy.recompute.gemm.glu_hidden_decode not in ('fp32','fp32_packed')):
        raise ValueError('hidden recompute quantization requires aligned separate row-major down dW with a supported (fp32/fp32 or bf16x2/bf16_bits) policy and matching rounding')
    # grad_h supplies shape metadata only to the down runner resolver. Never
    # retain it in the prepared state or pass it to the hidden quantizer.
    down_runner,dyc,_,downc=_partial_bwd_runner_from_context(down_context,'dw')
    both=policy.gradient_quantization=='recompute_both'
    if both:
        _validate(x,weight,down,activation)
        if grad_h.shape!=(m,h):
            raise ValueError('recomputed gradient shape mismatch')
        gate=_bwd_runner_for_shape(MXFP8Problem(m,2*h,k),gate_key,x.device)
        xc,wc=x,weight
        # The derivative output is unused when both quantized orientations are
        # produced. Match its small fake ABI with dH, which is never overwritten.
        dp,dp2=grad_h,None
    else:
        dp=x.new_empty((2*m,h))
        _,gate,dp2,xc,wc=_resolve_bwd_runner(dp.view(m,2*h),x,weight,gate_key)
    assert isinstance(gate.dx,_MatmulRunner) and isinstance(down_runner,_MatmulRunner)
    _run_derivative(xc,wc,grad_h,activation,policy,dp,grad_h,
        (gate.dx.quantized_a.view(2*m,h),gate.dx.scales_a.view(2*m,h//32)),
        (down_runner.quantized_b,down_runner.scales_b),
        hidden_quant_policy=(qb.quant_math,qb.quant_amax),
        gradient_transpose_out=(gate.dw.quantized_a,gate.dw.scales_a) if both else None)
    return (gate,dp2,xc,wc,None),down_runner,dyc,downc,both


def _consume_recomputed_all_bwd(prepared):
    gate,runner,dy,down,both=prepared
    dx,dgate,_=_consume_recomputed_gate_bwd(gate,gradient_transpose_quantized=both)
    ddown=torch.empty_like(down)
    runner.quant_a(dy,runner.quantized_a,runner.scales_a)
    runner.matmul(ddown)
    return dx,dgate,ddown


@torch.library.custom_op('rtx::mxfp8_mlp_recomputed_all_bwd',mutates_args=(),device_types='cuda')
def _recomputed_all_bwd_op(x:torch.Tensor,weight:torch.Tensor,grad_h:torch.Tensor,
        dy:torch.Tensor,down:torch.Tensor,activation:str,config_key:str,gate_key:str,down_key:str
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    return _consume_recomputed_all_bwd(_prepare_recomputed_all_bwd(
        x,weight,grad_h,dy,down,activation,config_key,gate_key,down_key))


@_recomputed_all_bwd_op.register_fake
def _recomputed_all_bwd_fake(x,weight,grad_h,dy,down,activation,config_key,gate_key,down_key):
    return x.new_empty(x.shape),weight.new_empty(weight.shape),down.new_empty(down.shape)


def _recomputed_gate_bwd_launch(x,weight,grad_h,activation,config_key,gate_key):
    return _consume_recomputed_gate_bwd(
        _prepare_recomputed_gate_bwd(x,weight,grad_h,activation,config_key,gate_key))


@torch.library.custom_op('rtx::mxfp8_mlp_recomputed_gate_bwd',mutates_args=(),device_types='cuda')
def _recomputed_gate_bwd_op(x:torch.Tensor,weight:torch.Tensor,grad_h:torch.Tensor,
                           activation:str,config_key:str,gate_key:str
                           )->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    return _recomputed_gate_bwd_launch(x,weight,grad_h,activation,config_key,gate_key)


@_recomputed_gate_bwd_op.register_fake
def _recomputed_gate_bwd_fake(x,weight,grad_h,activation,config_key,gate_key):
    return x.new_empty(x.shape),weight.new_empty(weight.shape),grad_h.new_empty(grad_h.shape)


@lru_cache(maxsize=32)
def _overlap_stream(device_index,caller_stream):
    return torch.cuda.Stream(device=device_index)


@torch.library.custom_op("rtx::mxfp8_mlp_parallel_backward",mutates_args=(),device_types="cuda")
def _parallel_backward_op(dp:torch.Tensor,x:torch.Tensor,gu:torch.Tensor,dy:torch.Tensor,
                          hidden:torch.Tensor,down:torch.Tensor,gate_key:str,down_key:str
                          )->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    from .fp8_bwd import _launch_bwd_out,_launch_dw_out
    dx=torch.empty_like(x)
    dg=torch.empty_like(gu)
    dd=torch.empty_like(down)
    with torch.cuda.device(x.device):
        caller=torch.cuda.current_stream(x.device)
        parallel=_overlap_stream(x.device.index,int(caller.cuda_stream))
        parallel.wait_stream(caller)
        with torch.cuda.stream(parallel):
            _launch_dw_out(dy,hidden,down,down_key,dd)
        _launch_bwd_out(dp,x,gu,gate_key,dx,dg)
        # Both branches consume caller-produced inputs; join before exposing
        # their outputs. Shared-memory proxy fences in the GEMM/TMA consumers
        # protect operand-slot reuse while these kernels execute concurrently.
        caller.wait_stream(parallel)
    return dx,dg,dd


@_parallel_backward_op.register_fake
def _parallel_backward_fake(dp,x,gu,dy,hidden,down,gate_key,down_key):
    return x.new_empty(x.shape),gu.new_empty(gu.shape),down.new_empty(down.shape)


@torch.compiler.assume_constant_result
def _backward_keys(key,m,k,h,o):
    from .fp8_bwd import _default_bwd_config, _intern_bwd_config
    from .glu import _config_key as glu_key
    c=_parse(key)
    gate=c.gate_backward or _default_bwd_config(MXFP8Problem(m,2*h,k))
    down=c.down_backward or _default_bwd_config(MXFP8Problem(m,o,h))
    return glu_key(c.gate_up),_intern_bwd_config(gate),_intern_bwd_config(down)


def _setup_context(ctx,inputs,output):
    x,gate_up,down,activation,key=inputs
    ctx.save_for_backward(x,gate_up,down)
    _setup_backward(ctx,x,gate_up,down,activation,key)


def _setup_backward(ctx,x,gate_up,down,activation,key):
    ctx.activation,ctx.key=activation,key
    policy=_resolved_policy(key)
    ctx.joint=policy.backward_recompute=="joint"
    ctx.overlap=policy.backward_overlap
    ctx.keys=_backward_keys(key,x.numel()//x.shape[-1],x.shape[-1],gate_up.shape[0]//2,down.shape[0])


def _backward(ctx,grad_output,*,independent_outputs=False,saved_hidden=None,normalized_inputs=None):
    from .glu import _glu_op
    from .fp8_bwd import _mxfp8_bwd_compiler_visible, _mxfp8_dx_compiler_visible, _mxfp8_dw_compiler_visible
    if independent_outputs:
        # Preserve the paired launch schedule but allocate disjoint gradient
        # storages for the enclosing runtime-selected custom-op boundary.
        from ._mlp_autotune import (
            _independent_bwd_launch as _mxfp8_bwd_compiler_visible,
            independent_dx as _mxfp8_dx_compiler_visible,
            independent_dw as _mxfp8_dw_compiler_visible,
        )
    if normalized_inputs is None:
        x,gate_up,down=ctx.saved_tensors
        need_x,need_gate,need_down=ctx.needs_input_grad[:3]
    else:
        x,gate_up,down=normalized_inputs
        need_x,need_gate,need_down,need_norm=ctx.needs_input_grad[:4]
        need_x = need_x or need_norm or (ctx.add and ctx.needs_input_grad[8])
    m,k=x.numel()//x.shape[-1],x.shape[-1]
    h=gate_up.shape[0]//2
    x2=x.view(m,k)
    dy=grad_output.reshape(m,down.shape[0]).contiguous()
    glu_key,gate_key,down_key=ctx.keys
    joint=ctx.joint and (need_x or need_gate)
    parallel_saved = saved_hidden is not None and ctx.overlap and need_x and need_gate and need_down
    if saved_hidden is not None:
        hidden=saved_hidden
    elif joint:
        # dH consumes dY/W only; the existing dX ABI needs a shape tensor.
        # This empty tensor is never read by that GEMM and launches no kernel.
        hidden=torch.empty((m,h),dtype=x.dtype,device=x.device)
    else:
        q,s=_glu_op(x2,gate_up,ctx.activation,"mxfp8",glu_key)
        hidden=_dequant_op(q,s,h)
        del q,s
    dh=ddown=None
    if need_x or need_gate:
        if need_down and not joint and not parallel_saved:
            dh,ddown=_mxfp8_bwd_compiler_visible(dy,hidden,down,down_key)
        elif joint and independent_outputs:
            # The private selected backward owns this fresh shape placeholder;
            # dX reads only dY and W. Fill it rather than allocating a second
            # MxH BF16 buffer. The general dispatcher ABI remains non-aliasing.
            dh=_mxfp8_dx_compiler_visible(dy,hidden,down,down_key,shape_only=True)
        else:
            dh=_mxfp8_dx_compiler_visible(dy,hidden,down,down_key)
    elif need_down:
        ddown=_mxfp8_dw_compiler_visible(dy,hidden,down,down_key)
    dx=dgate=None
    if need_x or need_gate:
        # Down backward has consumed the two-pass hidden (or the joint shape
        # placeholder). dH owns its own necessary reference until recompute.
        del hidden
        policy=_resolved_policy(ctx.key)
        if policy.hidden_quantization=='recompute' and need_x and need_gate and need_down:
            if independent_outputs:
                prepared=_prepare_recomputed_all_bwd(x2,gate_up,dh,dy,down,ctx.activation,ctx.key,gate_key,down_key)
                del dh
                dx,dgate,ddown=_consume_recomputed_all_bwd(prepared)
                del prepared
            else:
                dx,dgate,ddown=_recomputed_all_bwd_op(x2,gate_up,dh,dy,down,ctx.activation,ctx.key,gate_key,down_key)
                del dh
            return dx.view_as(x),dgate,ddown,None,None
        if policy.gradient_quantization=='recompute' and need_x and need_gate:
            if independent_outputs:
                prepared=_prepare_recomputed_gate_bwd(x2,gate_up,dh,ctx.activation,ctx.key,gate_key)
                del dh
                dx,dgate,hidden=_consume_recomputed_gate_bwd(prepared)
                del prepared
            else:
                dx,dgate,hidden=_recomputed_gate_bwd_op(x2,gate_up,dh,ctx.activation,ctx.key,gate_key)
                del dh
            if need_down:
                ddown=_mxfp8_dw_compiler_visible(dy,hidden,down,down_key)
            return dx.view_as(x),dgate,ddown,None,None
        separate=ctx.joint and policy.recompute_backend=='prequant' and policy.joint_output_storage=='separate'
        if separate:
            derivative=_separate_derivative_launch if independent_outputs else _separate_derivative_op
            dp,hidden=derivative(x2,gate_up,dh,ctx.activation,ctx.key)
        else:
            derivative = _derivative_launch if independent_outputs else _derivative_op
            dp=derivative(x2,gate_up,dh,ctx.activation,ctx.key)
        # The derivative is dH's last consumer. Same-stream allocator ordering
        # protects its queued read; do not retain it through the remaining GEMMs.
        del dh
        if parallel_saved:
            dx,dgate,ddown=_parallel_backward_op(dp,x2,gate_up,dy,saved_hidden,down,gate_key,down_key)
            return dx.view_as(x),dgate,ddown,None,None
        if ctx.joint:
            if not separate:
                hidden=dp[((2*m+7)//8)*8:]
            dp=dp[:2*m].view(m,2*h)
            if ctx.overlap and need_x and need_gate and need_down:
                dx,dgate,ddown=_parallel_backward_op(dp,x2,gate_up,dy,hidden,down,gate_key,down_key)
                return dx.view_as(x),dgate,ddown,None,None
            if need_down:
                ddown=_mxfp8_dw_compiler_visible(dy,hidden,down,down_key)
            del hidden
        if need_x and need_gate:
            dx,dgate=_mxfp8_bwd_compiler_visible(dp,x2,gate_up,gate_key)
        elif need_x:
            dx=_mxfp8_dx_compiler_visible(dp,x2,gate_up,gate_key)
        else:
            dgate=_mxfp8_dw_compiler_visible(dp,x2,gate_up,gate_key)
    return None if dx is None else dx.view_as(x),dgate,ddown,None,None


torch.library.register_autograd("rtx::mxfp8_mlp",_backward,setup_context=_setup_context)


@torch.compiler.assume_constant_result
def _training_default_key(m, k, h, o, saved):
    from ._mlp_schedules import training_default_key
    return training_default_key(m, k, h, o, saved)


def _implicit_training(x, gu, down, activation, precision, state):
    return (precision == "mxfp8" and activation == "silu"
            and (state == "recompute" or (state == "mxfp8" and down.requires_grad))
            and torch.is_grad_enabled() and (x.requires_grad or gu.requires_grad or down.requires_grad))


def mxfp8_mlp(x,gate_up_weight,down_weight,*,activation="silu",config=None,
              precision="mxfp8",backward_state="recompute",norm_weight=None,
              norm_policy="standard",norm_eps=1e-5,norm_warps=4,residual=None):
    """BF16 -> MXFP8 GLU -> MXFP8 down -> BF16 with first-order backward.

    By default saves only X and the two BF16 weights. Set backward_state to
    "mxfp8" or "bf16" to retain the product for down dW in that format.
    This keeps the forward precision policy unchanged. Quantization uses
    the linear layers' straight-through convention.
    Bias, dropout, residual addition, and higher-order gradients are not part
    of this operator. Omit config for shape-aware SwiGLU training defaults.
    An explicit MXFP8MLPConfig pins the schedule. Neither runs a search.

    Pass a contiguous RMSNorm affine vector as norm_weight for pre-norm
    SwiGLU with recomputation. "standard" writes normalized BF16, "dual"
    additionally packs the forward operand, and "checkpointed" packs only
    and reconstructs normalized BF16 for backward. All save the original
    residual and FP32 inverse RMS for normalization gradients.
    "checkpointed_fused" rebuilds both directional MXFP8 operands from
    that state for compatible joint backward plans. norm_warps="auto"
    benchmarks packing separately on first use. Warm before capture.

    ``precision='bf16_gate'`` instead uses BF16 gate forward with MXFP8 up/down
    and combined MXFP8 gate/up backward. ``'bf16'`` explicitly selects BF16
    projections. These traceable compositions retain FP32 activation/product
    and BF16 boundaries, but do not promise a two-kernel forward. Their eager
    training uses reentrant checkpointing and requires ``backward()``; use
    fullgraph compilation for compiled first-order gradients.
    """
    if norm_weight is not None:
        if (activation,precision,backward_state) != ("silu","mxfp8","recompute"):
            raise ValueError("pre-norm requires MXFP8 SwiGLU with recompute")
        from ._rms_mlp import normalized_mlp
        return normalized_mlp(x,gate_up_weight,down_weight,norm_weight,norm_eps,norm_policy,norm_warps,config,residual)
    if residual is not None or norm_policy != "standard" or norm_eps != 1e-5 or norm_warps != 4:
        raise ValueError("normalization options require norm_weight")
    if precision not in ("mxfp8","bf16_gate","bf16"):
        raise ValueError("precision must be mxfp8, bf16_gate, or bf16")
    if config is None:
        if _implicit_training(x,gate_up_weight,down_weight,activation,precision,backward_state):
            _validate(x,gate_up_weight,down_weight,activation)
            key = _training_default_key(x.numel()//x.shape[-1], x.shape[-1],
                                        down_weight.shape[1], down_weight.shape[0], backward_state=="mxfp8")
            if backward_state == "mxfp8":
                from ._saved_mlp import saved_mlp
                return saved_mlp(x,gate_up_weight,down_weight,activation,key,backward_state,False)[0]
            return _static_mlp(x,gate_up_weight,down_weight,activation,key)
        config = DEFAULT_MLP_CONFIG
    if backward_state != "recompute":
        from ._saved_mlp import check_state, saved_mlp
        check_state(backward_state)
        _validate(x,gate_up_weight,down_weight,activation)
        if not isinstance(config,MXFP8MLPConfig):
            raise TypeError("config must be MXFP8MLPConfig")
        if precision != "mxfp8" and torch.is_grad_enabled():
            from ._mlp_precision import saved_precision_mlp
            return saved_precision_mlp(x,gate_up_weight,down_weight,activation,config,precision,backward_state)
        if torch.is_grad_enabled() and down_weight.requires_grad:
            return saved_mlp(x,gate_up_weight,down_weight,activation,_config_key(config),backward_state,False)[0]
    if precision != "mxfp8":
        _validate(x,gate_up_weight,down_weight,activation)
        if not isinstance(config,MXFP8MLPConfig):
            raise TypeError("config must be MXFP8MLPConfig")
        from ._mlp_precision import recomputed_mlp
        shape=x.shape
        return recomputed_mlp(x.reshape(-1,shape[-1]),gate_up_weight,down_weight,
                              activation,config,precision).reshape(*shape[:-1],down_weight.shape[0])
    return _static_mlp(x,gate_up_weight,down_weight,activation,_config_key(config))


def _clear_runtime_caches(*, preserve_compiled=False):
    """Release compiled helper references without retaining model tensors."""
    import sys
    from ._mlp_inductor import LAUNCHERS
    before={"launchers":len(LAUNCHERS),"configs":_parse.cache_info().currsize}
    rms = sys.modules.get("rtx._rms_mlp")
    if rms is not None:
        before["rms_pack_warps"] = rms._PACK_WARPS.stats()
        if not preserve_compiled:
            rms._PACK_WARPS.clear()
    selected = sys.modules.get("rtx._mlp_autotune")
    if selected is not None:
        before['spec_metadata'] = selected._spec_mode_and_fixed_key.cache_info().currsize
        if not preserve_compiled:
            selected._spec_mode_and_fixed_key.cache_clear()
            selected._bound_plan.cache_clear()
        for name in ("FORWARDS", "BACKWARDS", "SELECTIONS"):
            cache = getattr(selected, name)
            before[name] = cache.stats()
            if preserve_compiled and name == "SELECTIONS":
                continue
            if preserve_compiled and name == "BACKWARDS":
                # Non-replay closures contain only metadata; replay closures
                # own captured inputs, scratch and graphs.
                for identity in tuple(cache):
                    if identity[-2]:
                        del cache[identity]
            else:
                cache.clear()
    if preserve_compiled:
        return before
    LAUNCHERS.clear()
    _parse.cache_clear()
    schedules = sys.modules.get("rtx._mlp_schedules")
    if schedules is not None:
        schedules.training_default.cache_clear()
        schedules.training_default_key.cache_clear()
    _overlap_stream.cache_clear()
    kernels=sys.modules.get("rtx.kernels.mxfp8_mlp")
    if kernels is not None:
        for name in ("compile_mixed_down","compile_glu_derivative","compile_dequant_hidden","compile_glu_with_down_quant","compile_prequant_glu_derivative"):
            function=getattr(kernels,name)
            before[name]=function.cache_info().currsize
            function.cache_clear()
    cooperative=sys.modules.get("rtx.kernels.mxfp8_glu_cooperative")
    if cooperative is not None:
        function=cooperative.compile_cooperative_glu
        before["compile_cooperative_glu"]=function.cache_info().currsize
        function.cache_clear()
    return before


class MXFP8MLP(torch.nn.Module):
    """Bias-free GLU MLP with recomputation or a saved gated product.

    Parameters and input/output are BF16. ``precision='mxfp8'`` uses MXFP8
    projections; ``'bf16_gate'`` protects the forward gate GEMM while keeping
    combined MXFP8 backward; ``'bf16'`` is an explicit compiler-managed fallback.
    Selective/BF16 recomputation uses reentrant checkpointing. Eager training then requires
    ``backward()`` rather than ``autograd.grad()``. Compile with fullgraph=True.
    ``hidden_features`` is the post-GLU width, not the packed 2H weight width.
    ``out_features`` defaults to ``in_features``. ``activation`` accepts silu,
    exact GELU, or ReLU. Backward is first-order STE. The default
    ``backward_state='recompute'`` retains no hidden activation. Select 'bf16'
    or 'mxfp8' to keep the product for down dW. Training tunes the requested
    storage mode and caches each mode separately. MXFP8 saved products can
    use fused decode and token-axis quantization. Private replay and preflight
    export require recomputation.
    With ``autotune='off'``, omitted configs use shape-aware schedules for
    recomputed and MXFP8-saved SwiGLU training. Explicit configs take precedence. Call
    ``autotune_`` before compilation to install a shape policy. Experimental
    ``autotune='balanced'`` selects on the first real input, using the shared
    ``tuning_policy`` (AutotunePolicy) and durable ``autotune_cache_dir``.
    ``training_mix`` and ``inference_mix`` optionally accept MLPExecutionMix
    workload counts for first-hit timing, with separate cache identities.
    They change only the tuning objective, never the number of public calls or
    numerical policy. They require autotune="cache" or "balanced". Omitted
    mixes preserve one training pair / one inference forward objectives.
    ``'cache'`` reuses a compatible winner or the explicit initial config,
    without searching. Automatic selection currently supports only mxfp8
    precision. A grad-enabled call tunes full forward/backward, not just
    forward. Configured shape overrides take precedence. Warm forward and
    backward before CUDA graph capture. Each forward owns its selected plan
    as CPU metadata. Saved modes also retain their product on the GPU.
    The following replay details apply to recomputation.
    Private CUDA replay stages inputs and copies outputs to preserve
    functional ownership. Broad performance qualification is pending; see
    docs/mlp_first_hit_plan_contract.md. Existing explicit execution is unchanged.
    Automatic Inductor CUDA graphs leave host-plan metadata uncaptured but replay
    the CUDA-only forward/backward bodies when requested by ``torch.compile``
    (for example ``mode='reduce-overhead'``). Replay is not always faster; the
    caller controls that option. These are cached CUDA launch graphs, not nested
    ``torch.compile`` functions. Manual warmed capture records the kernels
    directly, without private replay or staging. A cache entry owns static
    input/output buffers and scratch; no forward hidden activation is saved for
    backward. Cold setup executes warmup and capture; warm replay does neither.

    Construct on CPU/meta for checkpoint loading, then move to an SM12x CUDA
    device before execution. Only BF16 execution is supported. ``eval()`` does
    not freeze or prequantize weights. ``from_linears`` copies existing BF16
    gate/up/down projections without changing their source modules. Create a
    new optimizer after conversion: parameters are new objects.
    """
    def __init__(self,in_features,hidden_features,out_features=None,*,activation="silu",
                 config=None,precision="mxfp8",device=None,dtype=torch.bfloat16,
                 autotune="off",tuning_policy=None,autotune_cache_dir=None,
                 training_mix=None,inference_mix=None,backward_state="recompute",
                 measurement_mode="selected_direct"):
        super().__init__()
        out_features=in_features if out_features is None else out_features
        if any(type(v) is not int or v<=0 for v in (in_features,hidden_features,out_features)):
            raise ValueError("feature dimensions must be positive integers")
        if dtype!=torch.bfloat16:
            raise TypeError("MXFP8MLP parameters must be BF16")
        if activation not in ("silu","gelu","relu"):
            raise ValueError("activation must be silu, gelu, or relu")
        if config is not None and not isinstance(config,MXFP8MLPConfig):
            raise TypeError("config must be MXFP8MLPConfig")
        if precision not in ("mxfp8","bf16_gate","bf16"):
            raise ValueError("precision must be mxfp8, bf16_gate, or bf16")
        self.in_features,self.hidden_features,self.out_features=in_features,hidden_features,out_features
        self.activation,self.config=activation,config
        self.precision=precision
        from ._saved_mlp import check_state
        check_state(backward_state)
        self.backward_state=backward_state
        from ._mlp_autotune import deferred_spec
        self._first_hit_spec=deferred_spec(self.config,precision,autotune,tuning_policy,autotune_cache_dir,
                                           training_mix=training_mix,inference_mix=inference_mix,
                                           measurement_mode=measurement_mode,shape_default=config is None)
        self._shape_configs={}
        self._norm_plans={}
        self._bound_plans=False
        self.gate_up_weight=torch.nn.Parameter(torch.empty((2*hidden_features,in_features),device=device,dtype=dtype))
        self.down_weight=torch.nn.Parameter(torch.empty((out_features,hidden_features),device=device,dtype=dtype))
        self.reset_parameters()

    @property
    def config(self):
        """Explicit configuration or the base policy before shape resolution."""
        return DEFAULT_MLP_CONFIG if self._config is None else self._config

    @config.setter
    def config(self, value):
        self._config = value

    def reset_parameters(self):
        for weight in (self.gate_up_weight,self.down_weight):
            torch.nn.init.trunc_normal_(weight,std=.02,a=-.04,b=.04)

    @classmethod
    def from_linears(cls, gate, up, down, *, activation="silu", config=None,
                     precision="mxfp8",backward_state="recompute"):
        """Copy three bias-free BF16 ``nn.Linear`` projections into a fused MLP.

        Gate/up must share shape and ``requires_grad`` because they become one
        parameter. All projections must share device, dtype, and training mode.
        No casts, device moves, source mutations, or optimizer migration occur.
        ``activation`` must match the source model (``gelu`` means exact GELU).
        """
        layers=(gate,up,down)
        if any(not isinstance(layer,torch.nn.Linear) for layer in layers):
            raise TypeError("gate, up and down must be nn.Linear modules")
        if any(layer.bias is not None for layer in layers):
            raise ValueError("MXFP8MLP does not support projection biases")
        if (gate.in_features,gate.out_features)!=(up.in_features,up.out_features):
            raise ValueError("gate and up projection shapes must match")
        if down.in_features!=gate.out_features:
            raise ValueError("down input width must equal gate/up output width")
        if any(layer.weight.dtype!=torch.bfloat16 for layer in layers):
            raise TypeError("source projection weights must be BF16")
        if any(layer.weight.device!=gate.weight.device for layer in layers):
            raise ValueError("source projections must share a device")
        if gate.weight.is_meta:
            raise ValueError("from_linears requires materialized weights, not meta tensors")
        if any(layer.training!=gate.training for layer in layers):
            raise ValueError("source projections must share training mode")
        if gate.weight.requires_grad!=up.weight.requires_grad:
            raise ValueError("gate/up requires_grad must match for the packed parameter")
        # Avoid random initialization and RNG consumption while copying weights.
        result=cls(gate.in_features,gate.out_features,down.out_features,
                   activation=activation,config=config,precision=precision,device="meta",backward_state=backward_state)
        result.gate_up_weight=torch.nn.Parameter(
            torch.cat((gate.weight.detach(),up.weight.detach()),dim=0),
            requires_grad=gate.weight.requires_grad)
        result.down_weight=torch.nn.Parameter(down.weight.detach().clone().contiguous(),
                                               requires_grad=down.weight.requires_grad)
        return result.train(gate.training)

    def forward(self,x,*,norm_weight=None,norm_policy="standard",norm_eps=1e-5,norm_warps=4,residual=None):
        if hasattr(self, '_rtx_owned'):
            return self._rtx_owned(x,norm_weight=norm_weight,norm_eps=norm_eps,norm_policy=norm_policy,residual=residual)
        if residual is not None or norm_weight is not None or norm_policy != "standard" or norm_eps != 1e-5 or norm_warps != 4:
            config,precision=self._shape_configs.get(self._shape_key(x),(self._config,self.precision))
            if self._first_hit_spec is not None:
                if norm_weight is None or self._bound_plans:
                    raise ValueError("pre-norm requires norm_weight and unbound plans")
                signature = self._norm_key(x,norm_weight,norm_policy,norm_eps,residual)
                if signature not in self._norm_plans:
                    raise ValueError("call autotune_norm_ before compiling a pre-norm MLP")
                config,norm_warps = self._norm_plans[signature]
            return mxfp8_mlp(x,self.gate_up_weight,self.down_weight,activation=self.activation,
                             config=config,precision=precision,backward_state=self.backward_state,
                             norm_weight=norm_weight,norm_policy=norm_policy,norm_eps=norm_eps,norm_warps=norm_warps,
                             residual=residual)
        if self._bound_plans and (self._shape_configs or self.precision != 'mxfp8' or self.backward_state != "recompute"):
            raise RuntimeError('manual shape/precision overrides cannot bypass bound MLP plans, which require recomputation')
        if self._first_hit_spec is not None and self._shape_key(x) not in self._shape_configs:
            from ._mlp_autotune import selected_mlp
            training=torch.is_grad_enabled() and (x.requires_grad or self.gate_up_weight.requires_grad or self.down_weight.requires_grad)
            if training and self.backward_state != "recompute" and self.down_weight.requires_grad:
                from ._saved_mlp import selected_saved_mlp
                return selected_saved_mlp(x,self.gate_up_weight,self.down_weight,self.activation,
                                 self._first_hit_spec,self.backward_state,True)[0]
            return selected_mlp(x,self.gate_up_weight,self.down_weight,self.activation,self._first_hit_spec,training)[0]
        config,precision=self._shape_configs.get(self._shape_key(x),(self._config,self.precision))
        return mxfp8_mlp(x,self.gate_up_weight,self.down_weight,activation=self.activation,
                         config=config,precision=precision,backward_state=self.backward_state)

    @staticmethod
    def _shape_key(x):
        return (tuple(x.shape),str(x.device),str(x.dtype))

    def _norm_key(self,x,w,policy,eps,residual):
        return self._shape_key(x),str(w.dtype),policy,eps,residual is not None

    def autotune_norm_(self,x,*,norm_weight,norm_policy="standard",norm_eps=1e-5,residual=None):
        """Bind a pre-norm training plan before compilation. Residual mode returns (branch, sum)."""
        if self._first_hit_spec is None or self._bound_plans or self._shape_configs:
            raise ValueError("use automatic tuning without manual overrides for autotune_norm_")
        if self.activation!="silu" or self.backward_state!="recompute":
            raise ValueError("pre-norm requires recomputed MXFP8 SwiGLU")
        if torch.compiler.is_compiling() or not x.is_cuda or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm with CUDA tensors before compilation and capture")
        from ._rms_mlp import tune_norm
        signature=self._norm_key(x,norm_weight,norm_policy,norm_eps,residual)
        with torch.cuda.device(x.device):
            plan=tune_norm(x,self.gate_up_weight,self.down_weight,norm_weight,norm_eps,
                           norm_policy,residual,self._config,json.loads(self._first_hit_spec))
        if len(self._norm_plans)>=128 and signature not in self._norm_plans:
            self._norm_plans.pop(next(iter(self._norm_plans)))
        self._norm_plans[signature]=plan
        return self

    def configure_shape_(self,example_x,*,config=None,precision=None):
        """Install an explicit shape/device policy before compile/capture.

        At most 128 entries are retained, oldest first. No tensors are cached.
        Precision is never selected by autotuning. Entries are process-local,
        are not state_dict state, and must be reinstalled after device moves.
        Unseen shapes retain constructor settings. Recompile after mutation.
        """
        if torch.compiler.is_compiling():
            raise RuntimeError("configure_shape_ must run before torch.compile")
        if self._bound_plans:
            raise RuntimeError('manual shape overrides cannot bypass bound MLP plans; rebind explicitly')
        if example_x.device.type=="cuda":
            with torch.cuda.device(example_x.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("configure_shape_ must run before CUDA graph capture")
        config=self.config if config is None else config
        precision=self.precision if precision is None else precision
        if not isinstance(config,MXFP8MLPConfig):
            raise TypeError("config must be MXFP8MLPConfig")
        if precision not in ("mxfp8","bf16_gate","bf16"):
            raise ValueError("precision must be mxfp8, bf16_gate, or bf16")
        if example_x.ndim<2 or example_x.shape[-1]!=self.in_features:
            raise ValueError("example_x must have matching input features and rank >= 2")
        key=self._shape_key(example_x)
        self._shape_configs.pop(key,None)
        self._shape_configs[key]=(config,precision)
        if len(self._shape_configs)>128:
            self._shape_configs.pop(next(iter(self._shape_configs)))
        return self

    def policy_for(self,example_x,*,replay=False,with_source=False):
        """Inspect the current grad context's (config, precision) without tuning.

        Automatic plans are visible while resident in the first-hit cache.
        Before warmup or after eviction this returns the initial policy.
        Use replay=True for private Inductor replay of recomputed plans.
        Saved products always use direct selection. No disk access.
        Set with_source=True for a third field indicating where the
        configuration came from. "initial" means no resident selection.
        """
        def report(config, precision, source):
            return (config, precision, source) if with_source else (config, precision)
        training = torch.is_grad_enabled() and (example_x.requires_grad or
            self.gate_up_weight.requires_grad or self.down_weight.requires_grad)
        if self._bound_plans:
            from ._mlp_autotune import _bound_plan
            key = _bound_plan(self._first_hit_spec, tuple(example_x.shape),
                tuple(self.gate_up_weight.shape), tuple(self.down_weight.shape),
                str(example_x.device), str(example_x.dtype), self.activation, training, replay)
            return report(_parse(key), 'mxfp8', 'bound')
        override = self._shape_configs.get(self._shape_key(example_x))
        if override is not None:
            return report(*override, 'shape')
        if self._first_hit_spec is not None:
            from ._mlp_autotune import SELECTIONS, _selection_key
            state = self.backward_state if training and self.down_weight.requires_grad else "recompute"
            selection = SELECTIONS.peek(_selection_key(example_x,self.gate_up_weight,self.down_weight,
                self.activation,self._first_hit_spec,training,replay and state=="recompute",state))
            if selection is not None:
                return report(_parse(selection.key), 'mxfp8', selection.source)
            return report(self.config, self.precision, 'initial')
        elif self._config is None and _implicit_training(example_x, self.gate_up_weight,
                self.down_weight, self.activation, self.precision, self.backward_state):
            from ._mlp_schedules import training_default
            config = training_default(example_x.numel()//self.in_features, self.in_features,
                                      self.hidden_features, self.out_features, self.backward_state=="mxfp8")
            return report(config, self.precision, 'default')
        return report(self.config, self.precision, 'default' if self._config is None else 'explicit')

    def autotune_(self,example_x,**kwargs):
        """Tune before compilation/capture and install the winner on this module.

        Defaults to ``phase='train'`` (all three gradients), even in eval mode;
        pass ``phase='forward'`` for inference. Common bounds are ``max_trials``
        and ``time_budget_s``. ``output_dir`` persists trial evidence. The chosen
        schedule is installed only for the example's shape/device/dtype;
        unseen shapes retain constructor settings. Precision never changes.
        Retune for a new workload/device and recompile/recapture afterward.
        """
        if torch.compiler.is_compiling():
            raise RuntimeError("autotune_ must run before torch.compile")
        if self._bound_plans:
            raise RuntimeError('autotune_ cannot replace bound MLP plans; qualify and rebind explicitly')
        _validate(example_x,self.gate_up_weight,self.down_weight,self.activation)
        with torch.cuda.device(example_x.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("autotune_ must run before CUDA graph capture")
        from .autotune.mlp import tune_mxfp8_mlp
        initial,precision=self._shape_configs.get(self._shape_key(example_x),(self.config,self.precision))
        if (self._config is None and self._shape_key(example_x) not in self._shape_configs
                and kwargs.get("phase","train")=="train" and self.activation=="silu"
                and precision=="mxfp8" and self.backward_state in ("recompute","mxfp8")):
            from ._mlp_schedules import training_default
            kwargs.setdefault("qualification_incumbent", training_default(
                example_x.numel()//self.in_features, self.in_features, self.hidden_features,
                self.out_features, self.backward_state=="mxfp8"))
        self.tuning_result=tune_mxfp8_mlp(example_x,self.gate_up_weight,self.down_weight,
                                         activation=self.activation,initial=initial,precision=precision,
                                         backward_state=self.backward_state,**kwargs)
        self.configure_shape_(example_x,config=self.tuning_result.config,precision=precision)
        return self

    def export_tuning_spec(self, path=None):
        """Return a detached JSON-compatible exact first-hit specification.

        Optionally write it to a NEW file for disposable preflight. Requires
        recomputation, an explicit cache directory and automatic MXFP8 tuning configuration.
        Does not initialize CUDA, tune, or claim shape coverage. Shape-specific
        manual overrides cannot be represented and are rejected. Export before
        compilation; callers own file permissions and transport of cache paths.
        """
        if self.backward_state != "recompute":
            raise ValueError("MLP preflight requires backward_state='recompute'")
        spec = self._automatic_spec()
        if path is not None:
            import json
            from pathlib import Path
            with Path(path).open('x') as stream:
                json.dump(spec, stream, indent=2, sort_keys=True)
        return spec

    def _automatic_spec(self):
        if torch.compiler.is_compiling():
            raise RuntimeError('read the MLP tuning spec outside torch.compile')
        if self._first_hit_spec is None or self._shape_configs:
            raise ValueError('export requires automatic tuning without manual shape overrides')
        import json
        spec = json.loads(self._first_hit_spec)
        if not spec.get('cache_dir'):
            raise ValueError('export requires an explicit autotune_cache_dir')
        return spec

    def require_cached_(self):
        """Disable live tuning/fallback; require a disk winner on each new context.

        Call BEFORE compiling/capturing (recompile existing callers afterward).
        This is strict miss enforcement, not coverage verification or winner
        qualification. Training/inference, execution mix and replay contracts
        remain distinct. Parameters and durable winner files are unchanged.
        """
        import json
        spec = self._automatic_spec()
        spec.update(mode='cache', cache_miss='error')
        self._first_hit_spec = json.dumps(spec, sort_keys=True)
        return self

    def extra_repr(self):
        return (f"in_features={self.in_features}, hidden_features={self.hidden_features}, "
                f"out_features={self.out_features}, activation={self.activation!r}, precision={self.precision!r}, backward_state={self.backward_state!r}, bias=False")


from ._mlp_inductor import register as _register_inductor
_register_inductor()
