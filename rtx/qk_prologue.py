"""Per-token Q/K RMS normalization, split-half RoPE, and learned query scale."""

import json
import math
from dataclasses import asdict
from functools import lru_cache
from typing import Literal

import torch
from torch import Tensor, nn

from .autotune.effort import AutotunePolicy
from .formats.qk_mxfp8 import make_qk_mxfp8_tensor


@torch.compiler.assume_constant_result
def _encode_policy(policy):
    if policy is None:
        return "quick"
    if policy is False:
        return "off"
    if not isinstance(policy, AutotunePolicy):
        raise TypeError("tuning_policy must be None, False, or AutotunePolicy")
    return json.dumps(asdict(policy), sort_keys=True)


@lru_cache(maxsize=64)
def _decode_policy(key):
    if key == "quick":
        return None
    if key == "off":
        return False
    values = json.loads(key)
    values["predictor_heads"] = tuple(values["predictor_heads"])
    return AutotunePolicy(**values)


def _residual_unit(p):
    # One sixteenth of the E4M3 spacing, including subnormals.
    exponent = torch.frexp(p.abs().clamp_min(2.**-6)).exponent
    return torch.ldexp(torch.ones_like(p), exponent - 8)


def _cpu_forward(x, affine, sin, cos, eps, mx, refined=False):
    x32 = x.float()
    rstd = torch.rsqrt(x32.square().mean(-1) + eps)
    low, high = (x32 * rstd.unsqueeze(-1) * affine).chunk(2, -1)
    s, c = sin.unsqueeze(-2), cos.unsqueeze(-2)
    y = torch.cat((low * c - high * s, high * c + low * s), -1)
    if not mx:
        return y.to(x.dtype), x.new_empty((0,), dtype=torch.uint8), rstd
    blocks = y.unflatten(-1, (-1, 32))
    maximum = blocks.abs().amax(-1)
    mantissa, exponent = torch.frexp(maximum)
    # 448 = 0.875 * 2**9. Integer exponent selection also handles
    # values one FP32 ulp from a power-of-two scale boundary.
    raw = (exponent - 9 + (mantissa > 0.875) + 127).clamp(1, 254)
    raw = torch.where(maximum == 0, 1, raw)
    raw = torch.where(maximum.isinf(), 247, raw)
    raw = torch.where(maximum.isnan(), 255, raw).to(torch.uint8)
    block_scale = raw.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    data = (blocks / block_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    if refined:
        p = data.float()
        delta = ((blocks / block_scale - p) / _residual_unit(p)).round().clamp(-7, 7)
        low, high = (delta + 8).to(torch.uint8).reshape_as(x).chunk(2, -1)
        return data.reshape_as(x), raw, rstd, low | (high << 4)
    return data.reshape_as(x), raw, rstd


@torch.library.custom_op("rtx::qk_prologue_forward", mutates_args=(), tags=(torch.Tag.flexible_layout,))
def _forward(x: Tensor, affine: Tensor, sin: Tensor, cos: Tensor, eps: float,
             mx: bool, policy_key: str, log_gain: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    if x.device.type == "cpu":
        if log_gain is not None:
            affine = affine * log_gain.exp().unsqueeze(-1)
        return _cpu_forward(x, affine, sin, cos, eps, mx)
    if x.device.type != "cuda":
        raise ValueError("Q/K prologue requires CPU or CUDA tensors")
    return _cuda_forward(x, affine, sin, cos, eps, mx, policy_key, log_gain)


@torch.library.custom_op("rtx::qk_prologue_refined", mutates_args=(), tags=(torch.Tag.flexible_layout,))
def _refined_forward(x: Tensor, affine: Tensor, sin: Tensor, cos: Tensor, eps: float,
                     policy_key: str, log_gain: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if x.device.type == "cpu":
        if log_gain is not None:
            affine = affine * log_gain.exp().unsqueeze(-1)
        return _cpu_forward(x, affine, sin, cos, eps, True, refined=True)
    return _cuda_forward(x, affine, sin, cos, eps, True, policy_key, log_gain, refined=True)


@_refined_forward.register_fake
def _refined_fake(x, affine, sin, cos, eps, policy_key, log_gain=None):
    residual = x.new_empty((*x.shape[:-1], x.shape[-1] // 2), dtype=torch.uint8)
    return (*_forward_fake(x, affine, sin, cos, eps, True, policy_key, log_gain), residual)


def _cuda_forward(x, affine, sin, cos, eps, mx, policy_key, log_gain, out=None, *, refined=False):
    from .autotune.qk_prologue import select_config
    from .kernels.qk_prologue import forward

    cfg = select_config(x, affine, sin, cos, eps, mx, _decode_policy(policy_key), log_gain=log_gain, refined=refined)
    return forward(x, affine, sin, cos, eps, mx, cfg.rows, cfg.warps, log_gain=log_gain,
                   form=cfg.form, head_tile=cfg.head_tile, out=out, refined=refined)


@_forward.register_fake
def _forward_fake(x, affine, sin, cos, eps, mx, policy_key, log_gain=None):
    shape = (*x.shape[:-1], x.shape[-1] // 32) if mx else (0,)
    return (x.new_empty(x.shape, dtype=torch.float8_e4m3fn if mx else x.dtype),
            x.new_empty(shape, dtype=torch.uint8),
            x.new_empty(x.shape[:-1], dtype=torch.float32))



@torch.library.custom_op("rtx::qk_prologue_backward", mutates_args=(), device_types="cuda", tags=(torch.Tag.flexible_layout,))
def _backward_cuda(dy: Tensor, affine: Tensor, sin: Tensor, cos: Tensor, rstd: Tensor,
                   x: Tensor | None, payload: Tensor | None, scales: Tensor | None,
                   mask: int, policy_key: str, log_gain: Tensor | None = None,
                   round_dy: bool = False, residual: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    results = _cuda_backward(dy, affine, sin, cos, rstd, x, payload, scales, mask, policy_key, log_gain, round_dy=round_dy, residual=residual)
    return tuple(result if result is not None else dy.new_empty(0) for result in results)


def _cuda_backward(dy, affine, sin, cos, rstd, x, payload, scales, mask, policy_key, log_gain, out=None, *, round_dy=False, residual=None):
    from .autotune.qk_prologue import select_backward_config
    from .kernels.qk_prologue import backward
    dtype = torch.bfloat16 if round_dy else dy.dtype
    cfg = select_backward_config(dy, x, affine, sin, cos, rstd, payload, scales,
                                 mask, _decode_policy(policy_key), input_dtype=dtype, log_gain=log_gain, round_dy=round_dy, residual=residual)
    return backward(dy, affine, sin, cos, rstd, x, payload, scales,
                    need_dx=bool(mask & 1), need_affine=bool(mask & 2),
                    need_sin=bool(mask & 4), need_cos=bool(mask & 8), rows=cfg.rows, warps=cfg.warps,
                    input_dtype=dtype, round_dy=round_dy, head_tile=cfg.head_tile, form=cfg.form, log_gain=log_gain, out=out, residual=residual)


@_backward_cuda.register_fake
def _backward_fake(dy, affine, sin, cos, rstd, x, payload, scales, mask, policy_key, log_gain=None, round_dy=False, residual=None):
    return tuple(t.new_empty(t.shape, dtype=torch.bfloat16 if round_dy and i == 0 else t.dtype) if mask & (1 << i) else dy.new_empty(0)
                 for i, t in enumerate((dy, affine, sin, cos)))


@torch.library.custom_op("rtx::qk_prologue_gain_backward", mutates_args=(), device_types="cuda", tags=(torch.Tag.flexible_layout,))
def _gain_backward(d_effective: Tensor, weight: Tensor, log_gain: Tensor,
                   need_weight: bool, need_gain: bool) -> tuple[Tensor, Tensor]:
    from .kernels.qk_prologue import gain_backward
    return gain_backward(d_effective, weight, log_gain, need_weight, need_gain)


@_gain_backward.register_fake
def _gain_backward_fake(d_effective, weight, log_gain, need_weight, need_gain):
    return (weight.new_empty(weight.shape if need_weight else (0,)),
            log_gain.new_empty(log_gain.shape if need_gain else (0,)))


def _swap_head_sequence(t, layout):
    # Packed THD and dense BSHD already have heads next to channels.
    return t.transpose(1, 2) if layout == "BHSD" else t


class _Branch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, affine, sin, cos, eps, mx, state, policy_key, layout, log_gain, cu=None, bound=0, wide_dq=False):
        residual = None
        if mx and state == "residual":
            if cu is not None:
                raise ValueError("the residual state requires row-scaled Q/K")
            payload, scales, rstd, residual = _refined_forward(x, affine, sin, cos, eps, policy_key, log_gain)
        elif cu is None:
            payload, scales, rstd = _forward(x, affine, sin, cos, eps, mx, policy_key, log_gain)
        else:
            from ._qk_mxfp8_square import square_forward
            payload, scales, rstd = square_forward(x, affine, sin, cos, eps, log_gain, cu, bound)
        keep_input = not mx or state == "input"
        ctx.save_for_backward(x if keep_input else None, affine, sin, cos, rstd,
                              payload if mx else None, scales if mx else None, log_gain, residual)
        ctx.wide_dq = wide_dq
        ctx.layout = layout
        ctx.input_dtype = x.dtype
        ctx.policy_key = policy_key
        data = _swap_head_sequence(payload, layout)
        if mx:
            return make_qk_mxfp8_tensor(data, _swap_head_sequence(scales, layout), torch.float32 if wide_dq else x.dtype)
        return data

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, weight, sin, cos, rstd, payload, scales, log_gain, residual = ctx.saved_tensors
        dy = _swap_head_sequence(grad, ctx.layout).to(torch.float32 if ctx.wide_dq else ctx.input_dtype)
        need_x, need_weight, need_sin, need_cos = ctx.needs_input_grad[:4]
        need_gain = ctx.needs_input_grad[9]
        needs = (need_x, need_weight or need_gain, need_sin, need_cos)

        if dy.device.type == "cuda":
            mask = sum(1 << i for i, needed in enumerate(needs) if needed)
            outputs = _backward_cuda(dy, weight, sin, cos, rstd, x, payload, scales,
                                     mask, ctx.policy_key, log_gain, ctx.wide_dq, residual)
            dx, dw, ds, dc = (value if needed else None for value, needed in zip(outputs, needs))
        else:
            effective = weight
            if log_gain is not None:
                effective = weight * log_gain.exp().unsqueeze(-1)
            if x is None and dy.numel():
                torch._assert_async(((sin.square() + cos.square()) > 0).all() & (effective != 0).all(),
                                    "MXFP8 backward needs invertible RoPE and affine; use backward_state='input'")
            dx, dw, ds, dc = _cpu_backward(dy, effective, sin, cos, rstd, x, payload, scales,
                                           needs, ctx.input_dtype, residual)

        dlog = None
        if log_gain is not None and dw is not None:
            if dy.device.type == "cuda":
                dw, dlog = _gain_backward(dw, weight, log_gain, need_weight, need_gain)
            else:
                gain = log_gain.exp()
                dlog = (dw * weight).sum(-1) * gain if need_gain else None
                dw = dw * gain.unsqueeze(-1) if need_weight else None
        return (dx, dw if need_weight else None, ds, dc, None, None, None, None,
                None, dlog if need_gain else None) + (None,) * (len(ctx.needs_input_grad) - 10)


def _cpu_backward(dy, affine, sin, cos, rstd, x, payload, scales, needs_grad, input_dtype, residual=None):
    dy = dy.float()
    gy0, gy1 = dy.chunk(2, -1)
    c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
    ga = torch.cat((gy0 * c + gy1 * s, gy1 * c - gy0 * s), -1)
    y = None
    if payload is not None:
        scale = scales.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
        p = payload.float()
        if residual is not None:
            codes = torch.cat((residual & 15, residual >> 4), -1)
            p = p + (codes.float() - 8) * _residual_unit(p)
        y = (p.unflatten(-1, (-1, 32)) * scale).flatten(-2)
    if x is None:
        # Output-only VJP. Inverting scaled RoPE requires a nonsingular
        # rotation and affine. Use the input-saving mode for zero gains.
        determinant = c.square() + s.square()
        y0, y1 = y.chunk(2, -1)
        a = torch.cat(((y0 * c + y1 * s) / determinant,
                       (y1 * c - y0 * s) / determinant), -1)
        normalized = a / affine
    else:
        normalized = x.float() * rstd.unsqueeze(-1)
    dx = dw = ds = dc = None
    if needs_grad[0]:
        gx = ga * affine
        # <dL/dy, y> equals <dL/dnormalized, normalized> before
        # rounding. MX uses the actual stored output for this projection.
        dot = gx * normalized if y is None else dy * y
        dx = ((gx - normalized * dot.mean(-1, keepdim=True)) * rstd.unsqueeze(-1)).to(input_dtype)
    if needs_grad[1]:
        dw = (ga * normalized).sum(dim=tuple(range(dy.ndim - 2)))
    if needs_grad[2] or needs_grad[3]:
        a0, a1 = (normalized * affine).chunk(2, -1)
        if needs_grad[2]:
            ds = (gy1 * a0 - gy0 * a1).sum(-2)
        if needs_grad[3]:
            dc = (gy0 * a0 + gy1 * a1).sum(-2)
    return dx, dw, ds, dc


@torch.compiler.allow_in_graph
def _apply_branch(*args):
    # AOTAutograd traces the producer with the dense gradient supplied by the
    # dequantizing consumer. Dynamo would speculate a packed output tangent.
    return _Branch.apply(*args)


def _table(t, layout, batch, length, half):
    if t.shape[-1:] != (half,):
        raise ValueError("RoPE tables must have last dimension D/2")
    if layout == "THD":
        if t.ndim == 3 and t.shape[1] == 1:
            t = t.squeeze(1)
        if t.ndim != 2 or (t.shape[0] != 1 and t.shape[0] != length):
            raise ValueError("packed tables must broadcast to [T,D/2]")
        return t.expand(length, half)
    if t.ndim == 4 and t.shape[1] == 1:
        t = t.squeeze(1)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if (t.ndim != 3 or (t.shape[0] != 1 and t.shape[0] != batch)
            or (t.shape[1] != 1 and t.shape[1] != length)):
        raise ValueError("dense tables must broadcast to [B,S,D/2]")
    return t.expand(batch, length, half)


def _validate_options(eps, output_format, backward_state, dense_layout):
    if dense_layout not in ("BHSD", "BSHD"):
        raise ValueError("dense_layout must be BHSD or BSHD")
    if output_format not in ("dense", "mxfp8") or backward_state not in ("output", "input", "residual"):
        raise ValueError("invalid output_format or backward_state")
    if backward_state == "residual" and output_format != "mxfp8":
        raise ValueError("residual backward requires MXFP8 output")
    if not 0.0 < eps < math.inf:
        raise ValueError("eps must be positive and finite")


def qknorm_rope_scale(
    q: Tensor, k: Tensor, rmsnorm_weight: Tensor, scales: Tensor, sin: Tensor, cos: Tensor,
    eps: float = 1e-5, *, k_sin: Tensor | None = None, k_cos: Tensor | None = None,
    output_format: Literal["dense", "mxfp8"] = "dense", backward_state: Literal["output", "input", "residual"] = "output",
    tuning_policy: AutotunePolicy | Literal[False] | None = None, dense_layout: Literal["BHSD", "BSHD"] = "BHSD",
) -> tuple[Tensor, Tensor]:
    """Apply shared channel weights [2,1,D], split-half RoPE and exp(query log-scales).

    Packed inputs use [T,H,D]. Dense inputs default to [B,H,S,D]; use
    dense_layout="BSHD" for rtx.flash_attention. Positions are caller-owned.
    Pass k_sin and k_cos for independent key positions or unequal lengths.
    output_format="mxfp8" writes one E8M0 scale per 32 adjacent head channels.
    Output-only MX backward requires well-conditioned, nonzero affine and RoPE.
    backward_state="input" also saves the source for singular or ill-conditioned
    transforms. "residual" saves four correction bits per value for the inverse
    and RMS projection. Attention receives ordinary MXFP8 in all three modes.
    """
    if q.ndim not in (3, 4) or k.ndim != q.ndim or k.shape[-1] != q.shape[-1]:
        raise ValueError("Q and K must both be packed or dense with equal head width")
    d = q.shape[-1]
    if d not in (32, 64, 128):
        raise ValueError("D must be 32, 64 or 128")
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32) or k.dtype != q.dtype:
        raise ValueError("Q and K must share BF16, FP16 or FP32 dtype")
    _validate_options(eps, output_format, backward_state, dense_layout)
    layout = "THD" if q.ndim == 3 else dense_layout
    hi = 2 if layout == "BSHD" else 1
    hq, hk = q.shape[hi], k.shape[hi]
    if hq <= 0 or hk <= 0 or (q.ndim == 4 and q.shape[0] != k.shape[0]):
        raise ValueError("Q/K need positive head counts and matching dense batch")
    if rmsnorm_weight.shape != (2, 1, d) or scales.shape != (hq, 1, 1):
        raise ValueError("expected rmsnorm_weight [2,1,D] and query log-scales [Hq,1,1]")
    if (k_sin is None) != (k_cos is None):
        raise ValueError("supply both k_sin and k_cos")
    si = 0 if layout == "THD" else 2 if layout == "BHSD" else 1
    if k_sin is None:
        if q.shape[si] != k.shape[si]:
            raise ValueError("unequal sequence lengths require independent key tables")
        k_sin, k_cos = sin, cos
    if sin.shape != cos.shape or k_sin.shape != k_cos.shape:
        raise ValueError("each sin/cos pair must share its shape")
    params = (rmsnorm_weight, scales, sin, cos, k_sin, k_cos)
    if k.device != q.device or any(t.device != q.device or t.dtype != torch.float32 for t in params):
        raise ValueError("all tensors must share a device; affine, log-scales and tables must be FP32")
    policy_key = _encode_policy(tuning_policy)
    batch = 1 if layout == "THD" else q.shape[0]

    if backward_state == "residual" and not torch.is_grad_enabled():
        backward_state = "output"

    def branch(x, affine, s, c, log_gain=None):
        length = x.shape[si]
        return _apply_branch(_swap_head_sequence(x, layout), affine,
                             _table(s, layout, batch, length, d // 2),
                             _table(c, layout, batch, length, d // 2),
                             eps, output_format == "mxfp8", backward_state, policy_key,
                             layout, log_gain)

    return (branch(q, rmsnorm_weight[0].expand(hq, d), sin, cos, scales[:, 0, 0]),
            branch(k, rmsnorm_weight[1].expand(hk, d), k_sin, k_cos))


class RMSNormRoPEScale(nn.Module):
    """Apply per-head RMSNorm, split-half RoPE, and a learned query gain to Q and K.

    Set output_format="mxfp8" to write packed outputs and use them in backward.
    CUDA autotunes both passes by default. num_heads is the query head count.
    The FP32 parameters keep the checkpoint names rmsnorm_weight and scales.
    """

    def __init__(
        self, num_heads: int, head_dim: int, eps: float = 1e-5, *, initial_scale: float | None = None,
        output_format: Literal["dense", "mxfp8"] = "dense", backward_state: Literal["output", "input", "residual"] = "output",
        tuning_policy: AutotunePolicy | Literal[False] | None = None, dense_layout: Literal["BHSD", "BSHD"] = "BHSD",
        device: torch.device | str | None = None,
    ):
        super().__init__()
        if num_heads < 1 or head_dim not in (32, 64, 128):
            raise ValueError("expected positive query head count and D=32/64/128")
        _validate_options(eps, output_format, backward_state, dense_layout)
        _encode_policy(tuning_policy)
        self.initial_scale = head_dim ** -0.5 if initial_scale is None else initial_scale
        if not math.isfinite(self.initial_scale) or self.initial_scale <= 0:
            raise ValueError("initial_scale must be positive and finite")
        self.eps = eps
        self.output_format = output_format
        self.backward_state = backward_state
        self.tuning_policy = tuning_policy
        self.dense_layout = dense_layout
        self.rmsnorm_weight = nn.Parameter(torch.empty(2, 1, head_dim, dtype=torch.float32, device=device))
        self.scales = nn.Parameter(torch.empty(num_heads, 1, 1, dtype=torch.float32, device=device))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.rmsnorm_weight)
        nn.init.constant_(self.scales, math.log(self.initial_scale))

    def _apply(self, fn, recurse=True):
        def keep_fp32(t):
            target = fn(t)
            if target.is_meta or t.is_meta:
                return target.float()
            return t.to(device=target.device, dtype=torch.float32)
        return super()._apply(keep_fp32, recurse=recurse)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        for name in ("rmsnorm_weight", "scales"):
            if prefix + name in state_dict:
                state_dict[prefix + name] = state_dict[prefix + name].float()
        return super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, q: Tensor, k: Tensor, sin: Tensor, cos: Tensor, *,
                k_sin: Tensor | None = None, k_cos: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return qknorm_rope_scale(q, k, self.rmsnorm_weight, self.scales, sin, cos, self.eps,
                                 k_sin=k_sin, k_cos=k_cos, output_format=self.output_format,
                                 backward_state=self.backward_state, tuning_policy=self.tuning_policy,
                                 dense_layout=self.dense_layout)


from ._qk_prologue_inductor import register as _register_inductor

_register_inductor()
