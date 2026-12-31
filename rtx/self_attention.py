"""Bias-free packed self- and cross-attention from model activations to model activations."""

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .attention import _window
from ._attention_projection import BACKWARD_STRIDE, CORE_STRIDE, PANEL_STRIDE, describe, split_fits, valid_schedule
from ._qk_mxfp8_projected import _projected_qkv
from ._qk_mxfp8_schedule import (
    PANELS,
    PLANS,
    QUERY_HEADS,
    candidates,
    core_axes,
    panel_bucket,
    panel_plan,
    supports_cute,
)


@dataclass(frozen=True)
class MXFP8AttentionConfig:
    """Saved Q/K state and projection arithmetic for MXFP8 attention.

    projection_precision selects BF16 or MXFP8 Q/K/V projection arithmetic.
    The projected activations remain BF16 before Q/K normalization and RoPE.
    window_size=(left, right) selects inclusive sequence-local distances.
    The native window path uses Q/K normalization and fixed position tables.
    With qkv_projection="auto", separate projections are the seed.
    The tuner can combine projections that share an input gradient.
    This combines QKV in self-attention and only KV in cross-attention.
    Choose "separate" or "combined" to pin the projection implementation.
    Combining requires Q/K normalization, output state and fixed RoPE
    tables when supplied. The three parameters remain independent.

    output_storage="mxfp8" writes row-scaled O and uses native MXFP8
    products with dynamically packed output weights. "mxfp8_square"
    shares scales over 32 tokens in a sequence. By default backward uses the
    original BF16 weight for dO and decoded O for dW and softmax delta.
    All CuTe head layouts support BF16 and row-scaled O with this backward.
    Square scales, corrected O and MXFP8 projection gradients require
    8 query heads and 8 or 2 KV heads.
    Experimental output_backward="mxfp8" uses MXFP8 operands for both
    projection gradients and requires embed_dim divisible by 128.
    output_storage="mxfp8_residual" packs the attention result before
    projection with a four-bit correction per channel. Both projection
    products and attention backward use the corrected values.
    """

    backward_state: Literal["output", "input"] = "output"
    projection_precision: Literal["bf16", "mxfp8"] = "bf16"
    max_extra_scratch_bytes: int = 0
    qkv_projection: Literal["auto", "separate", "combined"] = "auto"
    output_storage: Literal["bf16", "mxfp8", "mxfp8_residual", "mxfp8_square"] = "bf16"
    output_backward: Literal["bf16", "mxfp8"] = "bf16"
    window_size: tuple[int, int] = (-1, -1)

    def __post_init__(self):
        _window(self.window_size, False)
        if self.output_backward not in ("bf16", "mxfp8"):
            raise ValueError("output_backward must be bf16 or mxfp8")
        if self.output_backward == "mxfp8" and self.output_storage not in ("mxfp8", "mxfp8_square"):
            raise ValueError("MXFP8 output_backward requires mxfp8 or mxfp8_square output_storage")
        if self.output_storage not in ("bf16", "mxfp8", "mxfp8_residual", "mxfp8_square"):
            raise ValueError("output_storage must be bf16, mxfp8, mxfp8_square or mxfp8_residual")
        if type(self.max_extra_scratch_bytes) is not int or self.max_extra_scratch_bytes < 0:
            raise ValueError("max_extra_scratch_bytes must be a nonnegative integer")
        if self.qkv_projection not in ("auto", "separate", "combined"):
            raise ValueError("qkv_projection must be auto, separate or combined")
        if self.backward_state not in ("output", "input"):
            raise ValueError("backward_state must be 'output' or 'input'")
        if self.projection_precision not in ("bf16", "mxfp8"):
            raise ValueError("projection_precision must be bf16 or mxfp8")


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


def _cute_output(config):
    return config.output_storage in ("bf16", "mxfp8") and config.output_backward == "bf16"


def _can_combine(tensors, config):
    return (config.backward_state == "output" and tensors[5] is not None
            and not any(t is not None and t.requires_grad for t in (*tensors[7:9], *tensors[10:])))


def _validate_pack(x, sin, cos, cu, bound, d, hq, hk):
    if type(bound) is not int:
        raise TypeError("max_seqlen must be a host int")
    if (cu.ndim != 1 or cu.dtype != torch.int32 or not supports_cute(
            hq, hk, d, cu.numel() - 1, bound, x.size(0))):
        raise ValueError("invalid int32 cu_seqlens, token count or max_seqlen")
    if (sin is None) != (cos is None) or (sin is not None and (
            sin.shape != (x.size(0), d // 2) or cos.shape != sin.shape)):
        raise ValueError("pass both compact sin and cos [T, head_dim/2] or neither")


def _validate(tensors, cu, bound, d, causal, eps, config, *, prepared=False):
    _validate_options(d, causal, eps, config)
    x, wq, wk, wv, wo, affine, gain, sin, cos, *context = tensors
    memory = context[0] if context else x
    if x.ndim != 2 or not x.size(1) or memory.ndim != 2 or not memory.size(1):
        raise ValueError("expected packed x [T, embed_dim]")
    width = x.size(1)
    if config.output_backward == "mxfp8" and width % 128:
        raise ValueError("MXFP8 output_backward requires embed_dim divisible by 128")
    if wq.ndim != 2 or wk.ndim != 2:
        raise ValueError("invalid projection shapes")
    hq, hk = wq.size(0) // d, wk.size(0) // d
    if (wq.shape != (hq*d, width) or wk.shape != (hk*d, memory.size(1))
            or wv.shape != wk.shape or wo.shape != (width, hq*d)
            or hq not in QUERY_HEADS or hk < 1 or hq % hk):
        raise ValueError("invalid projection shapes or query/KV head grouping")
    wide_pack = (cu[0] if context else cu).numel() > 65
    if wide_pack or hq != 8 or hk not in (2, 8) or config.window_size != (-1, -1):
        if not _cute_output(config) or not _can_combine(tensors, config):
            raise ValueError("this head geometry requires Q/K normalization, fixed tables, output state "
                             "and BF16 or row-scaled MXFP8 O with BF16 projection backward")
    # Both the joint projection and its gradient use signed 32-bit row indices.
    if config.qkv_projection != "separate" and _can_combine(tensors, config):
        if (x.size(0) * (hq if context else hq+2*hk) * d > 2**31
                or (context and memory.size(0) * 2*hk * d > 2**31)):
            raise ValueError("combined projection exceeds int32 indexing, use separate projections")
    if context:
        cu, cu_k = cu
        bound, bound_k = bound
        if cu.shape != cu_k.shape:
            raise ValueError("query and memory need the same number of sequence slots")
        _validate_pack(*context, cu_k, bound_k, d, hq, hk)
        if cu_k.device != x.device or not cu_k.is_contiguous():
            raise ValueError("expected contiguous KV offsets on the query device")
    _validate_pack(x, sin, cos, cu, bound, d, hq, hk)
    if affine is not None and affine.shape != (2, 1, d):
        raise ValueError("qk_weight must be [2, 1, head_dim]")
    if gain is not None and gain.shape != (hq, 1, 1):
        raise ValueError("log_gain must be [num_heads, 1, 1]")
    if any(t.dtype != torch.bfloat16 for t in (*tensors[:5], memory)):
        raise ValueError("expected BF16 activations and projection weights")
    if any(t is not None and t.dtype != torch.float32 for t in (*tensors[5:9], *tensors[10:])):
        raise ValueError("expected FP32 Q/K parameters and RoPE tables")
    checked = (x, *tensors[5:], cu) if prepared else (*tensors, cu)
    if (not x.is_cuda or any(p.device != x.device for p in tensors[1:5]) or
            any(t is not None and (t.device != x.device or not t.is_contiguous()) for t in checked)):
        raise ValueError("expected contiguous inputs on the same CUDA device")
    if config.qkv_projection == "combined" and not _can_combine(tensors, config):
        raise ValueError("combined QKV requires Q/K normalization, output state and fixed position tables")
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("MXFP8 attention uses atomic gradient accumulation")


def _validate_residual(x, residual):
    if residual is not None and (residual.shape != x.shape or residual.device != x.device
                                 or residual.dtype != x.dtype or not residual.is_contiguous()):
        raise ValueError("residual must match the contiguous BF16 input")


def _norm_key(norm, x):
    if norm is None:
        return None
    if type(norm) not in (nn.LayerNorm, nn.RMSNorm):
        raise TypeError("checkpoint_norm must be a LayerNorm or RMSNorm")
    if tuple(norm.normalized_shape) != (x.size(1),):
        raise ValueError("checkpoint_norm must normalize the embedding dimension")
    params = tuple(norm.parameters())
    if any(p.device != x.device or p.dtype not in (torch.bfloat16, torch.float32)
           or not p.is_contiguous() for p in params):
        raise ValueError("checkpoint_norm needs contiguous BF16 or FP32 parameters on the input device")
    if len(params) == 2 and params[0].dtype != params[1].dtype:
        raise ValueError("checkpoint_norm weight and bias must share a dtype")
    return (type(norm).__name__, norm.eps, tuple((p.dtype, p.requires_grad) for p in params))


def _normalize(norm, value):
    # CUDA LayerNorm requires matching activation and parameter dtypes
    # outside autocast. Keep FP32 parameters and cast back at the projection.
    if type(norm) is nn.LayerNorm and norm.weight is not None and norm.weight.dtype == torch.float32:
        value = value.float()
    return norm(value).bfloat16()


def _run(tensors, cu, bound, d, causal, eps, config, schedule, plan=0, *, checkpoint_norm=None, residual=None):
    x, wq, wk, wv, wo, affine, gain, sin, cos, *context = tensors
    if context:
        memory, sin_k, cos_k = context
        cu, cu_k = cu
        bound, bound_k = bound
    pack_o = "square" if config.output_storage == "mxfp8_square" else config.output_storage
    if config.output_backward == "mxfp8":
        pack_o = "mx_" + pack_o
    core, plan = divmod(plan, CORE_STRIDE)
    projection, plan = divmod(plan, PANEL_STRIDE)
    choice = panel_plan(plan, schedule, cu.numel() - 1)
    combined = config.qkv_projection == "combined" or choice.combined

    def linear(value, weight):
        from ._attention_projection import project as qkv_linear
        return qkv_linear(value, weight, config.projection_precision, projection)

    def project(value, *other):
        if other:
            source = other[0]
            if checkpoint_norm is not None:
                norm_q, norm_k = checkpoint_norm
                if norm_q is not None:
                    value = _normalize(norm_q, value)
                if norm_k is not None:
                    source = _normalize(norm_k, source)
            if combined:
                return linear(value, wq), linear(source, torch.cat((wk, wv)))
            return linear(value, wq), linear(source, wk), linear(source, wv)
        if checkpoint_norm is not None:
            value = _normalize(checkpoint_norm, value)
        if combined:
            # Keep three optimizer-visible parameters and contract dX once.
            return linear(value, torch.cat((wq, wk, wv), dim=0))
        return linear(value, wq), linear(value, wk), linear(value, wv)

    with torch.autocast("cuda", enabled=False):
        # Checkpoint the whole boundary. A checkpoint around just the norm
        # leaves the normalized activation live for the linear weight gradients.
        if checkpoint_norm is not None and torch.is_grad_enabled():
            projected = checkpoint(project, x, *context[:1], use_reentrant=False, preserve_rng_state=False)
        else:
            projected = project(x, *context[:1])
        if affine is not None:
            if gain is None:
                gain = affine.new_zeros((wq.size(0) // d, 1, 1))
            if sin is None:
                sin = affine.new_zeros((x.size(0), d // 2))
                cos = torch.ones_like(sin)
            if context and sin_k is None:
                sin_k = affine.new_zeros((memory.size(0), d // 2))
                cos_k = torch.ones_like(sin_k)
        if (config.window_size != (-1, -1) or choice.cute or cu.numel() > 65
                or wq.size(0) != 8*d or wk.size(0) not in (2*d, 8*d)):
            from ._mxfp8_cute_projected import projected_cute

            if combined and context:
                q, k = (value.unflatten(-1, (-1, d)) for value in projected)
                v = None
            elif combined:
                q = projected.view(x.size(0), -1, d)
                k = v = None
            else:
                q, k, v = (value.unflatten(-1, (-1, d)) for value in projected)
            forward = 8 if choice.rows == 64 else 0
            if choice.long_first:
                forward = 19 if d == 64 else 18
            backward, override = divmod(core, BACKWARD_STRIDE)
            return projected_cute(q, k, v, wo, affine, gain, sin, cos, cu, bound, causal, eps,
                                  residual, (override or forward, pack_o == "mxfp8", choice.restore_o, False, backward),
                                  cu_k if context else None, bound_k if context else 0,
                                  sin_k if context else None, cos_k if context else None,
                                  window=_window(config.window_size, causal)[1])
        if combined:
            from ._qk_mxfp8_encoder import combined_attention
            if context:
                q, kv = (value.unflatten(-1, (-1, d)) for value in projected)
                return combined_attention(kv, wo, affine, gain, sin, cos, eps, cu, bound, causal,
                                          plan, pack_o, residual, q, sin_k, cos_k, cu_k, bound_k)
            qkv = projected.view(x.size(0), -1, d)
            return combined_attention(qkv, wo, affine, gain, sin, cos, eps, cu, bound, causal, plan, pack_o, residual)
        q, k, v = (value.unflatten(-1, (-1, d)) for value in projected)
        return _projected_qkv(q, k, v, wo, affine, gain, sin, cos, cu, bound, eps=eps,
                              state=config.backward_state, tuning_policy=False,
                              causal=causal, schedule=schedule, plan=plan, pack_o=pack_o, residual=residual,
                              kv=(sin_k, cos_k, cu_k, bound_k) if context else None)


def _packed_args(tensors, memory, cu, bound, sin_k, cos_k, cu_k, bound_k, d, causal, eps, config, *, prepared=False):
    if memory is None:
        if any(t is not None for t in (sin_k, cos_k, cu_k, bound_k)):
            raise ValueError("KV metadata requires memory")
    else:
        if cu_k is None or bound_k is None:
            raise ValueError("memory requires cu_seqlens_k and max_seqlen_k")
        tensors = (*tensors, memory, sin_k, cos_k)
        cu, bound = (cu, cu_k), (bound, bound_k)
    _validate(tensors, cu, bound, d, causal, eps, config, prepared=prepared)
    causal, _ = _window(config.window_size, causal)
    return tensors, cu, bound, d, causal, eps, config


class MXFP8AttentionPlan(NamedTuple):
    """Immutable projected attention schedule for one compatible pack bucket."""

    signature: tuple
    index: int

    @property
    def name(self) -> str:
        core, low = divmod(self.index, CORE_STRIDE)
        code, panel = divmod(low, PANEL_STRIDE)
        name = panel_plan(panel, PANELS, self.signature[2] - 1).name
        if core:
            bwd, fwd = divmod(core, BACKWARD_STRIDE)
            name += f"/fwd{fwd}/bwd{bwd}"
        return name if code == 0 else name + "/" + "/".join(describe(code))


def _plan_key(args, checkpoint_norm=None, residual=None):
    tensors, cu, bound, d, causal, eps, config = args
    x = tensors[0]
    mask = tuple(t is not None and t.requires_grad and torch.is_grad_enabled() for t in tensors)
    context = tensors[9:]
    if context:
        cu, cu_k = cu
        bound, bound_k = bound
        memory = context[0]
        kv_key = (memory.size(1), panel_bucket(memory.size(0), cu_k.numel()-1, bound_k))
    else:
        bound_k, kv_key = bound, None
    norms = checkpoint_norm if context and checkpoint_norm is not None else (checkpoint_norm,)
    norm_key = tuple(_norm_key(norm, value) for norm, value in zip(norms, (x, *context[:1])))
    add_key = None if residual is None else residual is x
    for norm in norms:
        if norm is not None:
            mask += tuple(p.requires_grad and torch.is_grad_enabled() for p in norm.parameters())
    if residual is not None and residual is not x:
        mask += (residual.requires_grad and torch.is_grad_enabled(),)
    # Distinguish ties without storing tensors, addresses or offset contents.
    ties = tuple(tensors[i] is tensors[j] for i in range(1, 5) for j in range(1, i))
    key = (x.device.index, panel_bucket(x.size(0), cu.numel()-1, bound), cu.numel(),
           x.size(1), tensors[2].size(0) // d, d, causal, eps, config.backward_state,
           config.max_extra_scratch_bytes, tensors[5] is not None, tensors[7] is not None,
           tensors[6] is not None, config.qkv_projection, config.output_storage,
           config.output_backward, config.projection_precision, _can_combine(tensors, config), norm_key, add_key, mask, kv_key,
           bool(context and tensors[10] is not None), ties,
           # The rounded 2048 bucket also includes smaller KV bounds.
           d == 64 and not causal and bound_k >= 2048)
    if config.window_size != (-1, -1):
        key += (config.window_size,)
    return (*key, tensors[1].size(0) // d), mask


def _plan_choices(args, mask):
    tensors, cu, bound, d, causal, _, config = args
    kv_extent = None
    if len(tensors) > 9:
        kv_extent = tensors[9].size(0), bound[1]
        cu, bound = cu[0], bound[0]
    return candidates(tensors[0].size(0), cu.numel()-1, bound, d, tensors[2].size(0) // d, causal,
                      any(mask), config.max_extra_scratch_bytes, kv_extent=kv_extent, hq=tensors[1].size(0) // d,
                      native_only=config.window_size != (-1, -1),
                      combined=config.qkv_projection == "auto" and _can_combine(tensors, config),
                      cute=_cute_output(config) and _can_combine(tensors, config),
                      mx_backward=config.output_backward == "mxfp8",
                      native_dw=config.output_backward == "bf16" and mask[4]
                      and config.output_storage in ("mxfp8", "mxfp8_square"))


def _checked_index(plan, args, checkpoint_norm, residual):
    signature, mask = _plan_key(args, checkpoint_norm, residual)
    if (not isinstance(plan, MXFP8AttentionPlan) or plan.signature != signature
            or not _valid_plan(plan.index, _plan_choices(args, mask), args[-1], mask, args[0][1:4], signature[1][0], args)):
        raise ValueError("incompatible MXFP8 attention plan")
    return plan.index


def _core_axes(args, mask, panel):
    tensors, cu, bound, d, causal, _, _ = args
    hq, hk = tensors[1].size(0) // d, tensors[2].size(0) // d
    slots = (cu[0] if len(tensors) > 9 else cu).numel() - 1
    native = panel == 0 and (args[-1].window_size != (-1, -1) or hq != 8 or hk not in (2, 8) or slots > 64)
    if not (PLANS[panel].cute or native):
        return (), ()
    if len(tensors) > 9:
        cu, bound = cu[0], max(bound)
    batch = cu.numel() - 1
    forward, backward = core_axes(d, hq, hk, causal, batch, any(mask))
    if (backward and not causal and len(tensors) == 9 and (d, hq, hk, batch, bound) == (64, 16, 16, 50)
            and tensors[0].size(0) == batch * bound):
        backward = (40, *backward)
    if backward and causal and batch >= 16 and bound <= 1024 and hq == 4 * hk:
        # native_plan writes dK/dV directly here. Keep ownership local so
        # tuning cannot introduce a pair of global FP32 accumulation buffers.
        backward = (19, 27) if d == 64 else (20, 28)
    return forward, backward


def _valid_plan(index, choices, config, mask, weights=(), capacity=0, args=None):
    if type(index) is not int or index < 0:
        return False
    core, low = divmod(index, CORE_STRIDE)
    code, panel = divmod(low, PANEL_STRIDE)
    if panel not in choices:
        return False
    if core:
        if args is None:
            return False
        backward, forward = divmod(core, BACKWARD_STRIDE)
        fwd, bwd = _core_axes(args, mask, panel)
        if (forward and forward not in fwd) or (backward and backward not in bwd):
            return False
    return not code or (
        config.projection_precision == "mxfp8" and valid_schedule(code, any(mask))
        and split_fits(code, panel, weights, config.max_extra_scratch_bytes, capacity))


def mxfp8_attention(
    x: Tensor, q_weight: Tensor, k_weight: Tensor, v_weight: Tensor, out_weight: Tensor, *,
    head_dim: int, cu_seqlens: Tensor, max_seqlen: int, memory: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None, max_seqlen_k: int | None = None,
    qk_weight: Tensor | None = None, log_gain: Tensor | None = None,
    sin: Tensor | None = None, cos: Tensor | None = None,
    sin_k: Tensor | None = None, cos_k: Tensor | None = None,
    causal: bool = False, eps: float = 1e-5, config: MXFP8AttentionConfig = _DEFAULT,
    residual: Tensor | None = None, plan: MXFP8AttentionPlan | None = None,
) -> Tensor:
    """Projected packed self-attention or cross-attention with explicit linear weights.

    Pass memory and its own offsets and length bound for cross-attention.
    Each optional FP32 sin/cos pair rotates only its own stream.
    Prepare plan with rtx.autotune.tune_mxfp8_attention before compilation.
    """
    tensors = (x, q_weight, k_weight, v_weight, out_weight, qk_weight, log_gain, sin, cos)
    args = _packed_args(tensors, memory, cu_seqlens, max_seqlen, sin_k, cos_k,
                        cu_seqlens_k, max_seqlen_k, head_dim, causal, eps, config)
    _validate_residual(x, residual)
    index = 0 if plan is None else _checked_index(plan, args, None, residual)
    return _run(*args, PANELS, index, residual=residual)


class MXFP8Attention(nn.Module):
    """Packed SM120 self-attention or cross-attention with square-scaled MXFP8 arithmetic.

    Pass x for self-attention or x and memory for cross-attention. The
    optional kv_dim specifies the memory width and defaults to embed_dim.
    Set autotune="balanced" to tune each pack geometry before compilation.
    """

    def __init__(
        self, embed_dim: int, num_heads: int = 8, *, kv_dim: int | None = None, num_kv_heads: int | None = None,
        head_dim: int | None = None, causal: bool = False, qk_norm: bool = True,
        rope: bool = True, learnable_scale: bool = True, eps: float = 1e-5,
        precision: Literal["mxfp8"] = "mxfp8", config: MXFP8AttentionConfig = _DEFAULT,
        autotune: Literal["off", "balanced", "cache"] = "off", tuning_policy=None, autotune_cache_dir=None,
        device=None, dtype=torch.bfloat16,
    ):
        kv_dim = embed_dim if kv_dim is None else kv_dim
        super().__init__()
        if type(embed_dim) is not int or embed_dim <= 0:
            raise ValueError("embed_dim must be a positive integer")
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if (type(num_heads) is not int or num_heads not in QUERY_HEADS or
                type(num_kv_heads) is not int or num_kv_heads < 1 or num_heads % num_kv_heads):
            raise ValueError("expected 4/8/12/16/24/32 query heads and a KV head count dividing it")
        if head_dim is None:
            if embed_dim % num_heads:
                raise ValueError("provide head_dim when embed_dim is not divisible by num_heads")
            head_dim = embed_dim // num_heads
        _validate_options(head_dim, causal, eps, config)
        if any(type(flag) is not bool for flag in (qk_norm, rope, learnable_scale)):
            raise TypeError("qk_norm, rope and learnable_scale must be bool")
        if (config.window_size != (-1, -1) or num_heads != 8 or num_kv_heads not in (2, 8)) and (
                not qk_norm or not _cute_output(config) or config.backward_state != "output"):
            raise ValueError("this head geometry requires Q/K normalization, output state "
                             "and BF16 or row-scaled MXFP8 O with BF16 projection backward")
        if precision != "mxfp8" or dtype != torch.bfloat16:
            raise ValueError("expected precision='mxfp8' and dtype=torch.bfloat16")
        if autotune not in ("off", "balanced", "cache"):
            raise ValueError("autotune must be 'off', 'balanced' or 'cache'")
        if tuning_policy is not None:
            from .autotune.effort import AutotunePolicy
            if not isinstance(tuning_policy, AutotunePolicy):
                raise TypeError("tuning_policy must be an AutotunePolicy")
        if type(kv_dim) is not int or kv_dim <= 0:
            raise ValueError("kv_dim must be a positive integer")
        self.kv_dim = kv_dim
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
        self.k_proj = nn.Linear(kv_dim, num_kv_heads * head_dim, **factory)
        self.v_proj = nn.Linear(kv_dim, num_kv_heads * head_dim, **factory)
        self.out_proj = nn.Linear(num_heads * head_dim, embed_dim, **factory)
        self.register_parameter("qk_weight", nn.Parameter(torch.ones(
            2, 1, head_dim, dtype=torch.float32, device=device)) if qk_norm else None)
        self.register_parameter("log_gain", nn.Parameter(torch.zeros(
            num_heads, 1, 1, dtype=torch.float32, device=device)) if learnable_scale else None)

    def prepare_inference(self):
        """Snapshot eval weights for packed inference, cached memory and causal decode."""
        from ._prepared_attention import PreparedMXFP8Attention
        return PreparedMXFP8Attention(self)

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

    def _plan(self, args, samples=None, policy=None, *, explicit=False, checkpoint_norm=None,
              residual=None, compile_options=None):
        key, mask = _plan_key(args, checkpoint_norm, residual)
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
                           self.autotune == "cache", checkpoint_norm=checkpoint_norm, residual=residual,
                           compile_options=compile_options)
        if len(self._plans) >= 64 and key not in self._plans:
            self._plans.pop(next(iter(self._plans)))
        self._plans[key] = plan
        return plan

    def _prepare(self, x, memory, sin, cos, cu, bound, sin_k, cos_k, cu_k, bound_k,
                 checkpoint_norm, checkpoint_norm_kv, residual):
        if memory is None and self.kv_dim != self.embed_dim:
            raise ValueError("memory is required when kv_dim differs from embed_dim")
        if memory is None and checkpoint_norm_kv is not None:
            raise ValueError("checkpoint_norm_kv requires memory")
        tables = (sin, cos) if memory is None else (sin, cos, sin_k, cos_k)
        if any((table is not None) != self.rope for table in tables):
            raise ValueError("provide both sin and cos for each stream exactly when rope=True")
        tensors = (x, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
                   self.out_proj.weight, self.qk_weight, self.log_gain, sin, cos)
        args = _packed_args(tensors, memory, cu, bound, sin_k, cos_k, cu_k, bound_k,
                            self.head_dim, self.causal, self.eps, self.config, prepared=hasattr(self, '_rtx_owned'))
        _validate_residual(x, residual)
        norms = checkpoint_norm
        if memory is not None and (checkpoint_norm is not None or checkpoint_norm_kv is not None):
            norms = (checkpoint_norm, checkpoint_norm_kv)
        return args, norms

    def autotune_(self, x: Tensor, memory: Tensor | None = None, *, sin=None, cos=None,
                  cu_seqlens: Tensor, max_seqlen: int, sin_k=None, cos_k=None,
                  cu_seqlens_k=None, max_seqlen_k=None, workload_samples=None,
                  tuning_policy=None, compile_options=None, checkpoint_norm=None, checkpoint_norm_kv=None, residual=None):
        """Warm a bucket on host length lists or pairs of such lists when memory is present."""
        if self.autotune == "off":
            raise ValueError("construct with autotune='balanced' or 'cache' to warm attention plans")
        args, norms = self._prepare(x, memory, sin, cos, cu_seqlens, max_seqlen, sin_k, cos_k,
                                    cu_seqlens_k, max_seqlen_k, checkpoint_norm, checkpoint_norm_kv, residual)
        if hasattr(self, "_rtx_owned"):
            if compile_options is not None:
                raise ValueError("Optimizer-owned attention tunes native schedules only")
            self._rtx_owned.autotune(args, norms, workload_samples,
                                     self.tuning_policy if tuning_policy is None else tuning_policy,
                                     self.autotune_cache_dir, self.autotune == "cache")
            return self
        self._plan(args, workload_samples, tuning_policy,
                   explicit=workload_samples is not None or tuning_policy is not None or compile_options is not None,
                   compile_options=compile_options,
                   checkpoint_norm=norms, residual=residual)
        return self

    def plan_for(self, x: Tensor, memory: Tensor | None = None, *, cu_seqlens: Tensor, max_seqlen: int,
                 sin=None, cos=None, cu_seqlens_k=None, max_seqlen_k=None, sin_k=None, cos_k=None,
                 checkpoint_norm=None, checkpoint_norm_kv=None, residual=None) -> MXFP8AttentionPlan | None:
        """Return a warmed plan for this call or None. Never starts a search."""
        args, norms = self._prepare(x, memory, sin, cos, cu_seqlens, max_seqlen, sin_k, cos_k,
                                    cu_seqlens_k, max_seqlen_k, checkpoint_norm, checkpoint_norm_kv, residual)
        key, _ = _plan_key(args, norms, residual)
        index = self._plans.get(key)
        return None if index is None else MXFP8AttentionPlan(key, index)

    def forward(
        self, x: Tensor, memory: Tensor | None = None, *, cu_seqlens: Tensor, max_seqlen: int,
        sin: Tensor | None = None, cos: Tensor | None = None,
        cu_seqlens_k: Tensor | None = None, max_seqlen_k: int | None = None,
        sin_k: Tensor | None = None, cos_k: Tensor | None = None,
        checkpoint_norm: nn.LayerNorm | nn.RMSNorm | None = None,
        checkpoint_norm_kv: nn.LayerNorm | nn.RMSNorm | None = None, residual: Tensor | None = None,
        plan: MXFP8AttentionPlan | None = None,
    ) -> Tensor:
        """Return a BF16 result shaped like x. The _k arguments describe memory only."""
        args, norms = self._prepare(x, memory, sin, cos, cu_seqlens, max_seqlen, sin_k, cos_k,
                                    cu_seqlens_k, max_seqlen_k, checkpoint_norm, checkpoint_norm_kv, residual)
        if hasattr(self, '_rtx_owned'):
            if plan is not None:
                raise ValueError('Use the packed optimizer tuning path for owned projections')
            return self._rtx_owned(args, norms, residual)
        if plan is not None:
            plan = _checked_index(plan, args, norms, residual)
        elif self.autotune == "off":
            _norm_key(checkpoint_norm, x)
            _norm_key(checkpoint_norm_kv, memory)
            plan = 0
        else:
            plan = self._plan(args, checkpoint_norm=norms, residual=residual)
        return _run(*args, PANELS, plan, checkpoint_norm=norms, residual=residual)


def mxfp8_self_attention(
    x: Tensor, q_weight: Tensor, k_weight: Tensor, v_weight: Tensor, out_weight: Tensor, *,
    head_dim: int, cu_seqlens: Tensor, max_seqlen: int,
    qk_weight: Tensor | None = None, log_gain: Tensor | None = None,
    sin: Tensor | None = None, cos: Tensor | None = None,
    causal: bool = False, eps: float = 1e-5, config: MXFP8AttentionConfig = _DEFAULT,
    residual: Tensor | None = None, plan: MXFP8AttentionPlan | None = None,
) -> Tensor:
    """Packed SM120 self-attention with explicit weights and BF16 input and output.

    Weight matrices follow F.linear. Pass FP32 qk_weight [2,1,D] for RMSNorm,
    log_gain [num_heads,1,1] for exp-scaled queries and sin/cos [T,D/2] for split-half
    RoPE. Omitted transformations are identities. The attention scale is 1/sqrt(D).
    CUDA int32 offsets must start at zero, end at T and be nondecreasing with
    each length <= max_seqlen on every replay. Backward is first-order.
    An optional BF16 residual is added inside the output projection.
    """
    return mxfp8_attention(x, q_weight, k_weight, v_weight, out_weight, head_dim=head_dim,
                           cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, qk_weight=qk_weight,
                           log_gain=log_gain, sin=sin, cos=cos, causal=causal, eps=eps,
                           config=config, residual=residual, plan=plan)


class MXFP8SelfAttention(MXFP8Attention):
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
        super().__init__(embed_dim, num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                         causal=causal, qk_norm=qk_norm, rope=rope, learnable_scale=learnable_scale,
                         eps=eps, precision=precision, config=config, autotune=autotune,
                         tuning_policy=tuning_policy, autotune_cache_dir=autotune_cache_dir,
                         device=device, dtype=dtype)

    def _arguments(self, x, sin, cos, cu_seqlens, max_seqlen):
        return self._prepare(x, None, sin, cos, cu_seqlens, max_seqlen, None, None, None, None,
                             None, None, None)[0]

    def autotune_(self, x: Tensor, *, sin=None, cos=None, cu_seqlens: Tensor, max_seqlen: int,
                  workload_samples=None, tuning_policy=None, compile_options=None, checkpoint_norm=None, residual=None):
        """Warm a bucket before compilation. Optional host length lists replace the single example.

        Repeat a list to weight that pack more heavily. Each list must fit the
        example input, use the same slots and belong to the same geometry bucket.
        With autotune='cache' only load a compatible winner or use the seed.
        Pass the same checkpoint_norm, input and optional residual as in forward.
        """
        return super().autotune_(x, sin=sin, cos=cos, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                                 workload_samples=workload_samples, tuning_policy=tuning_policy, compile_options=compile_options,
                                 checkpoint_norm=checkpoint_norm, residual=residual)

    def forward(
        self, x: Tensor, *, sin: Tensor | None = None, cos: Tensor | None = None,
        cu_seqlens: Tensor, max_seqlen: int, checkpoint_norm: nn.LayerNorm | nn.RMSNorm | None = None,
        residual: Tensor | None = None,
        plan: MXFP8AttentionPlan | None = None,
    ) -> Tensor:
        """Return packed BF16 activations with caller-supplied sequence boundaries.

        For checkpoint_norm pass the caller's input LayerNorm or RMSNorm and
        the residual *before* that normalization. RTX checkpoints normalization
        and QKV projection together in training. Attention itself runs once.
        The norm and its parameters remain owned by the caller.
        Pass residual to add it in the output projection before BF16 rounding.
        """
        return super().forward(x, sin=sin, cos=cos, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                               checkpoint_norm=checkpoint_norm, residual=residual, plan=plan)


def mxfp8_cross_attention(
    x: Tensor, memory: Tensor, q_weight: Tensor, k_weight: Tensor, v_weight: Tensor, out_weight: Tensor, *,
    head_dim: int, cu_seqlens_q: Tensor, cu_seqlens_k: Tensor, max_seqlen_q: int, max_seqlen_k: int,
    qk_weight: Tensor | None = None, log_gain: Tensor | None = None,
    sin_q: Tensor | None = None, cos_q: Tensor | None = None,
    sin_k: Tensor | None = None, cos_k: Tensor | None = None,
    causal: bool = False, eps: float = 1e-5, config: MXFP8AttentionConfig = _DEFAULT,
    residual: Tensor | None = None, plan: MXFP8AttentionPlan | None = None,
) -> Tensor:
    """Packed SM120 cross-attention from BF16 query and memory activations.

    Each int32 CUDA offset vector must span its own input in nondecreasing
    order, with lengths within that side's bound on every replay. Slots
    correspond by index. Pass compact FP32 RoPE tables per stream or omit
    a pair to disable that rotation. Causal attention aligns the right ends.
    """
    return mxfp8_attention(x, q_weight, k_weight, v_weight, out_weight, memory=memory, head_dim=head_dim,
                           cu_seqlens=cu_seqlens_q, max_seqlen=max_seqlen_q, sin=sin_q, cos=cos_q,
                           cu_seqlens_k=cu_seqlens_k, max_seqlen_k=max_seqlen_k, sin_k=sin_k, cos_k=cos_k,
                           qk_weight=qk_weight, log_gain=log_gain, causal=causal, eps=eps,
                           config=config, residual=residual, plan=plan)


class MXFP8CrossAttention(MXFP8Attention):
    """Packed SM120 cross-attention with independent Q and KV lengths and RoPE tables.

    The query and result have shape [Tq, embed_dim]. Memory has shape
    [Tk, kv_dim], with kv_dim defaulting to embed_dim. Projection weights
    use the same state dict as MXFP8SelfAttention for matching widths.
    """

    def __init__(
        self, embed_dim: int, num_heads: int = 8, *, kv_dim: int | None = None, num_kv_heads: int | None = None,
        head_dim: int | None = None, causal: bool = False, qk_norm: bool = True,
        rope: bool = True, learnable_scale: bool = True, eps: float = 1e-5,
        precision: Literal["mxfp8"] = "mxfp8", config: MXFP8AttentionConfig = _DEFAULT,
        autotune: Literal["off", "balanced", "cache"] = "off", tuning_policy=None, autotune_cache_dir=None,
        device=None, dtype=torch.bfloat16,
    ):
        super().__init__(embed_dim, num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                         causal=causal, qk_norm=qk_norm, rope=rope, learnable_scale=learnable_scale,
                         eps=eps, precision=precision, config=config, autotune=autotune,
                         tuning_policy=tuning_policy, autotune_cache_dir=autotune_cache_dir,
                         device=device, dtype=dtype, kv_dim=kv_dim)

    def _arguments(self, x, memory, sin_q, cos_q, sin_k, cos_k, cu_seqlens_q, cu_seqlens_k,
                   max_seqlen_q, max_seqlen_k):
        return self._prepare(x, memory, sin_q, cos_q, cu_seqlens_q, max_seqlen_q, sin_k, cos_k,
                             cu_seqlens_k, max_seqlen_k, None, None, None)[0]

    def autotune_(self, x: Tensor, memory: Tensor, *, sin_q=None, cos_q=None, sin_k=None, cos_k=None,
                  cu_seqlens_q: Tensor, cu_seqlens_k: Tensor, max_seqlen_q: int, max_seqlen_k: int,
                  workload_samples=None, tuning_policy=None, compile_options=None, checkpoint_norm=None,
                  checkpoint_norm_kv=None, residual=None):
        """Warm both buckets together. Each host sample pairs query and memory length lists."""
        return super().autotune_(x, memory, sin=sin_q, cos=cos_q, cu_seqlens=cu_seqlens_q,
                                 max_seqlen=max_seqlen_q, sin_k=sin_k, cos_k=cos_k,
                                 cu_seqlens_k=cu_seqlens_k, max_seqlen_k=max_seqlen_k,
                                 checkpoint_norm_kv=checkpoint_norm_kv,
                                 workload_samples=workload_samples, tuning_policy=tuning_policy, compile_options=compile_options,
                                 checkpoint_norm=checkpoint_norm, residual=residual)

    def plan_for(self, x, memory, *, cu_seqlens_q, max_seqlen_q, sin_q=None, cos_q=None, **kwargs):
        """Inspect a warmed cross-attention plan using the legacy query keywords."""
        return super().plan_for(x, memory, cu_seqlens=cu_seqlens_q, max_seqlen=max_seqlen_q,
                                sin=sin_q, cos=cos_q, **kwargs)

    def forward(
        self, x: Tensor, memory: Tensor, *, cu_seqlens_q: Tensor, cu_seqlens_k: Tensor,
        max_seqlen_q: int, max_seqlen_k: int, sin_q: Tensor | None = None, cos_q: Tensor | None = None,
        sin_k: Tensor | None = None, cos_k: Tensor | None = None,
        checkpoint_norm: nn.LayerNorm | nn.RMSNorm | None = None,
        checkpoint_norm_kv: nn.LayerNorm | nn.RMSNorm | None = None, residual: Tensor | None = None,
        plan: MXFP8AttentionPlan | None = None,
    ) -> Tensor:
        """Apply Q to x and K/V to memory. The optional residual belongs to the query stream."""
        return super().forward(x, memory, sin=sin_q, cos=cos_q, cu_seqlens=cu_seqlens_q,
                                 max_seqlen=max_seqlen_q, sin_k=sin_k, cos_k=cos_k,
                                 cu_seqlens_k=cu_seqlens_k, max_seqlen_k=max_seqlen_k,
                                 checkpoint_norm_kv=checkpoint_norm_kv,
                               checkpoint_norm=checkpoint_norm, residual=residual, plan=plan)
