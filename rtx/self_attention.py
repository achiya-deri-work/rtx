"""Bias-free packed self-attention from model activations to model activations."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._qk_mxfp8_projected import _projected_qkv
from ._qk_mxfp8_schedule import PANELS, panel_bucket, supports_panels


@dataclass(frozen=True)
class MXFP8AttentionConfig:
    """Saved Q/K state and projection arithmetic for MXFP8 self-attention."""

    backward_state: Literal["output", "input"] = "output"
    projection_precision: Literal["bf16"] = "bf16"
    max_extra_scratch_bytes: int = 0

    def __post_init__(self):
        if type(self.max_extra_scratch_bytes) is not int or self.max_extra_scratch_bytes < 0:
            raise ValueError("max_extra_scratch_bytes must be a nonnegative integer")
        if self.backward_state not in ("output", "input"):
            raise ValueError("backward_state must be 'output' or 'input'")
        if self.projection_precision != "bf16":
            raise ValueError("only projection_precision='bf16' is supported")


_DEFAULT = MXFP8AttentionConfig()


def _validate_options(head_dim, causal, eps, config):
    if type(head_dim) is not int or head_dim not in (64, 128):
        raise ValueError("head_dim must be 64 or 128")
    if type(causal) is not bool:
        raise TypeError("causal must be a host bool")
    if not 0 < eps < math.inf:
        raise ValueError("eps must be positive and finite")
    if not isinstance(config, MXFP8AttentionConfig):
        raise TypeError("expected MXFP8AttentionConfig")


def _validate(tensors, cu, bound, d, causal, eps, config):
    _validate_options(d, causal, eps, config)
    x, wq, wk, wv, wo, affine, gain, sin, cos = tensors
    if type(bound) is not int:
        raise TypeError("max_seqlen must be a host int")
    if x.ndim != 2 or not x.size(1):
        raise ValueError("expected packed x [T, embed_dim]")
    tokens, width = x.shape
    if (wq.shape != (8*d, width) or wk.shape not in ((2*d, width), (8*d, width))
            or wv.shape != wk.shape or wo.shape != (width, 8*d)):
        raise ValueError("invalid projection shapes for 8 query heads and 2 or 8 KV heads")
    if (cu.ndim != 1 or cu.dtype != torch.int32 or not supports_panels(
            8, wk.size(0) // d, d, cu.numel() - 1, bound, tokens)):
        raise ValueError("invalid int32 cu_seqlens, token count or max_seqlen")
    if (sin is None) != (cos is None) or (sin is not None and (
            sin.shape != (tokens, d // 2) or cos.shape != sin.shape)):
        raise ValueError("pass both compact sin and cos [T, head_dim/2] or neither")
    if affine is not None and affine.shape != (2, 1, d):
        raise ValueError("qk_weight must be [2, 1, head_dim]")
    if gain is not None and gain.shape != (8, 1, 1):
        raise ValueError("log_gain must be [8, 1, 1]")
    if any(t.dtype != torch.bfloat16 for t in tensors[:5]):
        raise ValueError("expected BF16 activations and projection weights")
    if any(t is not None and t.dtype != torch.float32 for t in tensors[5:]):
        raise ValueError("expected FP32 Q/K parameters and RoPE tables")
    if not x.is_cuda or any(t is not None and (t.device != x.device or not t.is_contiguous())
                            for t in (*tensors, cu)):
        raise ValueError("expected contiguous inputs on the same CUDA device")
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("MXFP8 self-attention uses atomic gradient accumulation")


def _run(tensors, cu, bound, d, causal, eps, config, schedule, plan=0):
    x, wq, wk, wv, wo, affine, gain, sin, cos = tensors
    with torch.autocast("cuda", enabled=False):
        # Each GEMM writes the exact contiguous THD layout consumed by packing.
        q = F.linear(x, wq).view(x.size(0), 8, d)
        k = F.linear(x, wk).view(x.size(0), -1, d)
        v = F.linear(x, wv).view(x.size(0), -1, d)
        if affine is not None:
            if gain is None:
                gain = affine.new_zeros((8, 1, 1))
            if sin is None:
                sin = affine.new_zeros((x.size(0), d // 2))
                cos = torch.ones_like(sin)
        return _projected_qkv(q, k, v, wo, affine, gain, sin, cos, cu, bound, eps=eps,
                              state=config.backward_state, tuning_policy=False,
                              causal=causal, schedule=schedule, plan=plan)


def mxfp8_self_attention(
    x: Tensor, q_weight: Tensor, k_weight: Tensor, v_weight: Tensor, out_weight: Tensor, *,
    head_dim: int, cu_seqlens: Tensor, max_seqlen: int,
    qk_weight: Tensor | None = None, log_gain: Tensor | None = None,
    sin: Tensor | None = None, cos: Tensor | None = None,
    causal: bool = False, eps: float = 1e-5, config: MXFP8AttentionConfig = _DEFAULT,
) -> Tensor:
    """Packed SM120 self-attention with explicit weights and BF16 input and output.

    Weight matrices follow F.linear. Pass FP32 qk_weight [2,1,D] for RMSNorm,
    log_gain [8,1,1] for exp-scaled queries and sin/cos [T,D/2] for split-half
    RoPE. Omitted transformations are identities. The attention scale is 1/sqrt(D).
    CUDA int32 offsets must start at zero, end at T and be nondecreasing with
    each length <= max_seqlen on every replay. Backward is first-order.
    """
    tensors = (x, q_weight, k_weight, v_weight, out_weight, qk_weight, log_gain, sin, cos)
    args = (tensors, cu_seqlens, max_seqlen, head_dim, causal, eps, config)
    _validate(*args)
    return _run(*args, PANELS)


class MXFP8SelfAttention(nn.Module):
    """Packed SM120 self-attention with BF16 projections and square-scaled MXFP8 attention.

    Inputs and outputs are [T, embed_dim]. By default applies per-head Q/K
    RMSNorm, split-half RoPE and a learned per-query-head log gain. Provide
    compact FP32 sin/cos when rope=True. Construct once per attention layer.
    Set autotune='balanced' to compare FP32-dQ panel plans on eager first use.
    Warm each tuned shape before fullgraph compilation or CUDA graph capture.
    """

    def __init__(
        self, embed_dim: int, num_heads: int = 8, *, num_kv_heads: int | None = None,
        head_dim: int | None = None, causal: bool = False, qk_norm: bool = True,
        rope: bool = True, learnable_scale: bool = True, eps: float = 1e-5,
        precision: Literal["mxfp8"] = "mxfp8", config: MXFP8AttentionConfig = _DEFAULT,
        autotune: Literal["off", "balanced", "cache"] = "off", tuning_policy=None, autotune_cache_dir=None,
        device=None, dtype=torch.bfloat16,
    ):
        super().__init__()
        if type(embed_dim) is not int or embed_dim <= 0:
            raise ValueError("embed_dim must be a positive integer")
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if (type(num_heads) is not int or num_heads != 8 or
                type(num_kv_heads) is not int or num_kv_heads not in (2, 8)):
            raise ValueError("expected 8 query heads and 2 or 8 KV heads")
        if head_dim is None:
            if embed_dim % num_heads:
                raise ValueError("provide head_dim when embed_dim is not divisible by num_heads")
            head_dim = embed_dim // num_heads
        _validate_options(head_dim, causal, eps, config)
        if any(type(flag) is not bool for flag in (qk_norm, rope, learnable_scale)):
            raise TypeError("qk_norm, rope and learnable_scale must be bool")
        if precision != "mxfp8" or dtype != torch.bfloat16:
            raise ValueError("expected precision='mxfp8' and dtype=torch.bfloat16")
        if autotune not in ("off", "balanced", "cache"):
            raise ValueError("autotune must be 'off', 'balanced' or 'cache'")
        if tuning_policy is not None:
            from .autotune.effort import AutotunePolicy
            if not isinstance(tuning_policy, AutotunePolicy):
                raise TypeError("tuning_policy must be an AutotunePolicy")
        self.tuning_policy = tuning_policy
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.num_kv_heads, self.head_dim = num_kv_heads, head_dim
        self.qk_norm, self.rope, self.learnable_scale = qk_norm, rope, learnable_scale
        self.causal, self.eps, self.precision = causal, eps, precision
        self.config, self.autotune = config, autotune
        self.autotune_cache_dir = autotune_cache_dir
        self._plans = {}
        factory = dict(bias=False, device=device, dtype=dtype)
        self.q_proj = nn.Linear(embed_dim, num_heads * head_dim, **factory)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * head_dim, **factory)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * head_dim, **factory)
        self.out_proj = nn.Linear(num_heads * head_dim, embed_dim, **factory)
        self.register_parameter("qk_weight", nn.Parameter(torch.ones(
            2, 1, head_dim, dtype=torch.float32, device=device)) if qk_norm else None)
        self.register_parameter("log_gain", nn.Parameter(torch.zeros(
            num_heads, 1, 1, dtype=torch.float32, device=device)) if learnable_scale else None)

    def _apply(self, fn, recurse=True):
        # Preserve FP32 values when a parent applies .bfloat16() to the model.
        def keep_fp32(t):
            target = fn(t)
            if target.dtype == t.dtype:
                return target
            return t.to(device=target.device) if not t.is_meta else target.float()

        if recurse:
            for child in self.children():
                child._apply(fn)
        self._plans.clear()
        return super()._apply(keep_fp32, recurse=False)

    def _arguments(self, x, sin, cos, cu_seqlens, max_seqlen):
        if self.rope != (sin is not None and cos is not None) or (sin is None) != (cos is None):
            raise ValueError("provide both sin and cos exactly when rope=True")
        tensors = (x, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
                   self.out_proj.weight, self.qk_weight, self.log_gain, sin, cos)
        args = (tensors, cu_seqlens, max_seqlen, self.head_dim, self.causal, self.eps, self.config)
        _validate(*args)
        return args

    def _plan(self, args, samples=None, policy=None, *, explicit=False):
        tensors, cu, bound, d, causal, eps, config = args
        x = tensors[0]
        mask = tuple(t is not None and t.requires_grad and torch.is_grad_enabled() for t in tensors)
        key = (x.device.index, panel_bucket(x.size(0), cu.numel()-1, bound), cu.numel(),
               self.embed_dim, self.num_kv_heads, d, causal, eps, config.backward_state,
               config.max_extra_scratch_bytes, self.qk_norm, self.rope, self.learnable_scale, mask)
        plan = self._plans.get(key)
        if plan is not None and not explicit:
            return plan
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            if self.autotune == "cache" and not explicit:
                return 0
            raise RuntimeError("warm balanced attention with autotune_ before compilation or capture")
        from .autotune.self_attention import select_plan
        plan = select_plan(args, key, mask, self.autotune_cache_dir,
                           self.tuning_policy if policy is None else policy, samples,
                           self.autotune == "cache")
        if len(self._plans) >= 64 and key not in self._plans:
            self._plans.pop(next(iter(self._plans)))
        self._plans[key] = plan
        return plan

    def autotune_(self, x: Tensor, *, sin=None, cos=None, cu_seqlens: Tensor, max_seqlen: int,
                  workload_samples=None, tuning_policy=None):
        """Warm a bucket before compilation. Optional host length lists replace the single example.

        Repeat a list to weight that pack more heavily. Each list must fit the
        example input, use the same slots and belong to the same geometry bucket.
        With autotune='cache' only load a compatible winner or use the seed.
        """
        if self.autotune == "off":
            raise ValueError("construct with autotune='balanced' or 'cache' to warm attention plans")
        self._plan(self._arguments(x, sin, cos, cu_seqlens, max_seqlen), workload_samples,
                   tuning_policy, explicit=workload_samples is not None or tuning_policy is not None)
        return self

    def forward(
        self, x: Tensor, *, sin: Tensor | None = None, cos: Tensor | None = None,
        cu_seqlens: Tensor, max_seqlen: int,
    ) -> Tensor:
        """Return packed BF16 activations. The caller supplies valid sequence boundaries."""
        args = self._arguments(x, sin, cos, cu_seqlens, max_seqlen)
        plan = self._plan(args) if self.autotune != "off" else 0
        return _run(*args, PANELS, plan)
