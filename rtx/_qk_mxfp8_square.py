"""Experimental packed Q/K producer for transpose-invariant MX training."""
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from ._qk_mxfp8_schedule import PAIRED, WIDE_DQ
from .kernels.qk_mxfp8_ds import _square_mx, _square_row_scales
from .qk_prologue import _apply_branch, _encode_policy


@triton.jit
def _produce(X, W, SIN, COS, GAIN, CU, OUT, CODES, RSTD, H: tl.constexpr, D: tl.constexpr,
             EPS: tl.constexpr, WH: tl.constexpr, UNIFORM: tl.constexpr, MAX_Q: tl.constexpr):
    block, head, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if UNIFORM:
        start, end = b * MAX_Q, (b + 1) * MAX_Q
    else:
        start, end = tl.load(CU + b), tl.load(CU + b + 1)
        if start + block * 32 >= end:
            return
    token = start + block * 32 + tl.arange(0, 32)
    row = token * H + head
    d = tl.arange(0, D)
    valid = token < end
    x = tl.load(X + row[:, None] * D + d[None, :], valid[:, None], 0.).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) * (1. / D) + EPS)
    tl.store(RSTD + row, rstd, valid)
    weight = tl.load(W + head * WH + d).to(tl.float32)
    if GAIN is not None:
        weight = weight * tl.exp(tl.load(GAIN + head).to(tl.float32))
    x = (x * rstd[:, None]) * weight[None, :]
    # Split-half pairs become the final dimension for tl.split/join.
    lo, hi = tl.split(x.reshape(32, 2, D // 2).permute(0, 2, 1))
    pos = token[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :]
    sin = tl.load(SIN + pos, valid[:, None], 0.)
    cos = tl.load(COS + pos, valid[:, None], 0.)
    rotated = tl.join(lo * cos - hi * sin, hi * cos + lo * sin).permute(0, 2, 1).reshape(32, D)
    payload, codes = _square_mx(rotated, 32, D)
    tl.store(OUT + row[:, None] * D + d[None, :], payload, valid[:, None])
    tl.store(CODES + row[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :],
             _square_row_scales(codes, 32, D), valid[:, None])


def _outputs(x):
    return (x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((*x.shape[:-1], x.size(-1)//32), dtype=torch.uint8),
            x.new_empty(x.shape[:-1], dtype=torch.float32))


@triton_op("rtx::qk_mxfp8_square_prologue", mutates_args={})
def square_forward(x: Tensor, affine: Tensor, sin: Tensor, cos: Tensor, eps: float,
                   gain: Tensor | None, cu: Tensor, bound: int) -> tuple[Tensor, Tensor, Tensor]:
    if (x.ndim != 3 or x.size(-1) not in (32, 64, 128) or not x.is_contiguous()
            or affine.shape != x.shape[1:] or affine.stride(-1) != 1
            or sin.shape != (x.shape[0], x.size(-1) // 2)
            or cos.shape != sin.shape or not sin.is_contiguous() or not cos.is_contiguous()
            or any(t.device != x.device for t in (affine, sin, cos, cu))
            or cu.ndim != 1 or cu.dtype != torch.int32 or not cu.is_contiguous()
            or cu.numel() < 1 or bound < 0 or x.size(0) > (cu.numel() - 1) * bound
            or (gain is not None and (gain.device != x.device or gain.shape != (x.size(1),)
                                      or not gain.is_contiguous()))):
        raise ValueError("square QK requires contiguous THD inputs and compact position tables")
    data, scales, rstd = _outputs(x)
    batch = cu.numel() - 1
    if x.numel():
        with torch.cuda.device(x.device.index):
            wrap_triton(_produce)[(triton.cdiv(bound, 32), x.size(1), batch)](
                x, affine, sin, cos, gain, cu, data, scales, rstd, x.size(1), x.size(2), eps,
                affine.stride(0), x.size(0) == batch * bound, bound, num_warps=4,
            )
    return data, scales, rstd


@square_forward.register_fake
def _square_fake(x, affine, sin, cos, eps, gain, cu, bound):
    return _outputs(x)


def square_prologue(layer, q, k, sin, cos, cu, bound, *, schedule=0):
    """Packed self-attention adapter for the private training experiment."""
    if (q.ndim != 3 or k.ndim != 3 or q.device != k.device or q.dtype != k.dtype
            or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1] or cu.ndim != 1
            or not cu.is_contiguous() or cu.dtype != torch.int32 or cu.device != q.device
            or (cu.numel() - 1) * bound < q.shape[0]):
        raise ValueError("expected packed Q/K and matching self-attention offsets")
    # The logical Q dtype controls the dense tangent that autograd accepts.
    # Stored E4M3 bytes and scales are independent of this choice.
    wide_dq = schedule in WIDE_DQ
    if wide_dq and q.dtype != torch.bfloat16:
        raise ValueError("wide dQ requires a BF16 source")
    if (schedule in PAIRED and layer.backward_state == "output" and (layer.tuning_policy is None or layer.tuning_policy is False)
            and not sin.requires_grad and not cos.requires_grad and k.size(1) in (2, 8)
            and q.size(1) == 8 and q.size(2) in (64, 128) and k.dtype == torch.bfloat16 and q.size(0) > 0
            and layer.rmsnorm_weight.shape == (2, 1, q.size(2)) and layer.scales.shape == (8, 1, 1)
            and layer.rmsnorm_weight.is_contiguous() and layer.scales.is_contiguous()):
        from ._qk_mxfp8_encoder import paired_prologue
        return paired_prologue(q, k, layer.rmsnorm_weight, layer.scales, sin, cos, layer.eps, cu, bound)
    policy = _encode_policy(layer.tuning_policy)

    def branch(x, weight, gain):
        return _apply_branch(x, weight.expand(x.size(1), -1), sin, cos, layer.eps, True,
                             layer.backward_state, policy, "THD", gain, cu, bound, wide_dq and gain is not None)

    return (branch(q, layer.rmsnorm_weight[0], layer.scales[:, 0, 0]),
            branch(k, layer.rmsnorm_weight[1], None))
