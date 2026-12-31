"""SM120 FlashAttention with BF16 operands or native MXFP8 Q/K."""

import math
from typing import NamedTuple

import torch
from torch import Tensor

# Public plans retain their original Triton inference tile IDs 1 through 4.
_CUTE_INFERENCE_TILE = 5


def _lse_shape(q):
    # FA4 stores the query position in the last dimension for both layouts.
    return (*q.shape[:-3], q.shape[-2], q.shape[-3])


def _check_arch(device):
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("rtx.flash_attention requires an SM120 CUDA device")


def _fa4_operand(t):
    # CuTe vectorizes BF16 rows in groups of 8. Its SM120 backward cache
    # doesn't distinguish statically broadcast stride-zero dimensions.
    # clone() also canonicalizes unusual singleton strides for which PyTorch
    # is_contiguous() can be true. FA4 itself checks the pointer alignment.
    strides = t.stride()
    if strides[-1] != 1 or any(s == 0 or s % 8 for s in strides[:-1]):
        return t.clone(memory_format=torch.contiguous_format)
    return t


@torch.library.custom_op("rtx::flash_attention_forward", mutates_args=(), device_types="cuda")
def _flash_forward(
    q: Tensor, k: Tensor, v: Tensor, cu_q: Tensor | None, cu_k: Tensor | None,
    max_q: int, max_k: int, causal: bool, scale: float, tile: int = 0, backward_tile: int = 0,
) -> tuple[Tensor, Tensor]:
    _check_arch(q.device)
    if q.numel() == 0 or k.numel() == 0:
        return q.new_zeros(q.shape), q.new_full(_lse_shape(q), -math.inf, dtype=torch.float32)
    from . import _fa4_backend

    return _fa4_backend.forward(_fa4_operand(q), _fa4_operand(k), _fa4_operand(v),
                                cu_q, cu_k, max_q, max_k, causal, scale, tile)


@_flash_forward.register_fake
def _forward_fake(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, tile=0, backward_tile=0):
    return q.new_empty(q.shape), q.new_empty(_lse_shape(q), dtype=torch.float32)


@torch.library.custom_op("rtx::flash_attention_sink_forward", mutates_args=(), device_types="cuda")
def _flash_sink_forward(
    q: Tensor, k: Tensor, v: Tensor, cu_q: Tensor | None, cu_k: Tensor | None,
    max_q: int, max_k: int, causal: bool, scale: float, sink: Tensor | None,
    tile: int = 0, backward_tile: int = 0,
) -> tuple[Tensor, Tensor]:
    _check_arch(q.device)
    if q.numel() == 0 or k.numel() == 0:
        if sink is None:
            lse = q.new_zeros(_lse_shape(q), dtype=torch.float32)
        else:
            lse = sink.transpose(-1, -2).clone(memory_format=torch.contiguous_format)
        return q.new_zeros(q.shape), lse
    from . import _fa4_backend

    return _fa4_backend.forward_with_sink(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, sink, tile)


@_flash_sink_forward.register_fake
def _sink_forward_fake(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, sink, tile=0, backward_tile=0):
    return _forward_fake(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale)


@torch.library.custom_op("rtx::flash_attention_backward", mutates_args=(), device_types="cuda")
def _flash_backward(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, dout: Tensor, lse: Tensor,
    cu_q: Tensor | None, cu_k: Tensor | None, max_q: int, max_k: int,
    causal: bool, scale: float, dlse: Tensor | None, backward_tile: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    _check_arch(q.device)
    if q.numel() == 0 or k.numel() == 0:
        return q.new_zeros(q.shape), k.new_zeros(k.shape), v.new_zeros(v.shape)
    from . import _fa4_backend

    return _fa4_backend.backward(_fa4_operand(q), _fa4_operand(k), _fa4_operand(v),
                                 out, _fa4_operand(dout), lse, cu_q, cu_k,
                                 max_q, max_k, causal, scale, dlse, backward_tile)


@_flash_backward.register_fake
def _backward_fake(q, k, v, out, dout, lse, cu_q, cu_k, max_q, max_k, causal, scale, dlse, backward_tile=0):
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)


@torch.library.custom_op("rtx::flash_attention_sink_backward", mutates_args=(), device_types="cuda")
def _flash_sink_backward(
    q: Tensor, k: Tensor, v: Tensor, dout: Tensor, cu_q: Tensor | None, cu_k: Tensor | None,
    max_q: int, max_k: int, causal: bool, scale: float, sink: Tensor | None, dlse: Tensor | None, backward_tile: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _check_arch(q.device)
    if q.numel() == 0 or k.numel() == 0:
        dsink = q.new_zeros(q.shape[:-1], dtype=torch.float32)
        if sink is not None and dlse is not None:
            dsink = torch.where(torch.isneginf(sink), dsink, dlse.transpose(-1, -2)).contiguous()
        return q.new_zeros(q.shape), k.new_zeros(k.shape), v.new_zeros(v.shape), dsink
    from . import _fa4_backend

    return _fa4_backend.backward_with_sink(q, k, v, dout, cu_q, cu_k,
                                           max_q, max_k, causal, scale, sink, dlse, backward_tile)


@_flash_sink_backward.register_fake
def _sink_backward_fake(q, k, v, dout, cu_q, cu_k, max_q, max_k, causal, scale, sink, dlse, backward_tile=0):
    return (q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape),
            q.new_empty(q.shape[:-1], dtype=torch.float32))


def _save_attention(ctx, inputs, output):
    q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, *tiles = inputs
    ctx.backward_tile = tiles[1] if len(tiles) > 1 else 0
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
    ctx.options = (max_q, max_k, causal, scale)
    ctx.set_materialize_grads(False)


def _attention_grad(ctx, dout, dlse):
    q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
    do = torch.zeros_like(out) if dout is None else dout.contiguous()
    grads = _flash_backward(q, k, v, out, do, lse, cu_q, cu_k,
                            *ctx.options, dlse.contiguous() if dlse is not None else None, ctx.backward_tile)
    return (*grads, *([None] * (len(ctx.needs_input_grad) - 3)))


def _save_sink_attention(ctx, inputs, output):
    q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, sink, *tiles = inputs
    ctx.backward_tile = tiles[1] if len(tiles) > 1 else 0
    # Strong real-key mass can round O to V in BF16, and an absolute FP32 LSE
    # can lose log(2) at large offsets. Recompute centered quantities in backward.
    ctx.save_for_backward(q, k, v, cu_q, cu_k, sink)
    ctx.options = (max_q, max_k, causal, scale)
    ctx.set_materialize_grads(False)


def _sink_attention_grad(ctx, dout, dlse):
    q, k, v, cu_q, cu_k, sink = ctx.saved_tensors
    do = torch.zeros_like(q, memory_format=torch.contiguous_format) if dout is None else dout.contiguous()
    dq, dk, dv, dsink = _flash_sink_backward(q, k, v, do, cu_q, cu_k, *ctx.options, sink,
                                              dlse.contiguous() if dlse is not None else None, ctx.backward_tile)
    grads = (dq, dk, dv, None, None, None, None, None, None, dsink if ctx.needs_input_grad[9] else None)
    return (*grads, *([None] * (len(ctx.needs_input_grad) - len(grads))))


_flash_forward.register_autograd(_attention_grad, setup_context=_save_attention)
_flash_sink_forward.register_autograd(_sink_attention_grad, setup_context=_save_sink_attention)


def _max_length(bound, extent, batch, packed, name):
    if bound is None:
        return extent
    if isinstance(bound, bool) or not isinstance(bound, (int, torch.SymInt)):
        raise TypeError(f"{name} must be a host integer or None")
    if bound < 0 or (batch * bound if packed else bound) < extent:
        raise ValueError(f"{name} is too small for the input shape")
    return min(bound, extent)


def _normalize(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, scale):
    mx = False
    if any(type(t) is not Tensor for t in (q, k, v)):
        from .formats.qk_mxfp8 import QKMXFP8Tensor

        mx = isinstance(q, QKMXFP8Tensor)
        if mx != isinstance(k, QKMXFP8Tensor) or isinstance(v, QKMXFP8Tensor):
            raise TypeError("MXFP8 attention requires both Q and K from the prologue and BF16 V")
    if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError("q, k and v must all be dense [B,S,H,D] or packed [T,H,D]")
    if k.shape != v.shape or k.shape[-1] != q.shape[-1] or q.shape[-1] not in (64, 128):
        raise ValueError("k and v must have the same shape and all head widths must equal 64 or 128")
    if k.shape[-2] < 1 or q.shape[-2] < 1 or q.shape[-2] % k.shape[-2]:
        raise ValueError("the query head count must be a positive multiple of the KV head count")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise TypeError("rtx.flash_attention requires BF16 q, k and v")
    if k.device != q.device or v.device != q.device or q.device.type not in ("cuda", "meta"):
        raise ValueError("q, k and v must share one SM120 CUDA device")

    packed = q.ndim == 3
    if packed:
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise ValueError("packed q, k and v require both cu_seqlens_q and cu_seqlens_k")
        for cu in (cu_seqlens_q, cu_seqlens_k):
            if cu.ndim != 1 or cu.dtype != torch.int32 or cu.device != q.device:
                raise ValueError("cu_seqlens must be 1-D int32 tensors on the query device")
        if cu_seqlens_q.shape != cu_seqlens_k.shape or cu_seqlens_q.shape[0] == 0:
            raise ValueError("both cu_seqlens must have shape [batch_size + 1]")
        batch = cu_seqlens_q.shape[0] - 1
        if batch == 0 and (q.shape[0] or k.shape[0]):
            raise ValueError("an empty packed batch must contain zero tokens")
        cu_seqlens_q = cu_seqlens_q.contiguous()
        cu_seqlens_k = cu_seqlens_k.contiguous()
    else:
        if cu_seqlens_q is not None or cu_seqlens_k is not None:
            raise ValueError("cu_seqlens apply only to packed [T,H,D] inputs")
        batch = q.shape[0]
        if k.shape[0] != batch:
            raise ValueError("dense q, k and v must have the same batch size")

    max_q = _max_length(max_seqlen_q, q.shape[-3], batch, packed, "max_seqlen_q")
    max_k = _max_length(max_seqlen_k, k.shape[-3], batch, packed, "max_seqlen_k")
    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    elif not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale):
        raise ValueError("scale must be a finite host scalar")
    return mx, cu_seqlens_q, cu_seqlens_k, batch, max_q, max_k, float(scale)


class FlashAttentionPlan(NamedTuple):
    """Immutable result of rtx.autotune.tune_flash_attention."""

    signature: tuple
    tile: int
    backward_tile: int = 0


def _plan_signature(q, k, v, batch, max_q, max_k, causal, scale, inference_precision,
                    sink_logit=None, mx=False, window=(-1, -1)):
    if isinstance(sink_logit, Tensor):
        sink = (sink_logit.dtype, tuple(sink_logit.stride()), sink_logit.requires_grad and torch.is_grad_enabled())
    else:
        sink = sink_logit
    signature = (q.device.index, tuple(q.shape), tuple(k.shape), tuple(q.stride()), tuple(k.stride()),
            tuple(v.stride()), batch, max_q, max_k, causal, scale, inference_precision,
            tuple(t.requires_grad and torch.is_grad_enabled() for t in (q, k, v)),
            torch.are_deterministic_algorithms_enabled(), sink, mx)
    return signature if window == (-1, -1) else (*signature, window)


def _interleaved_gqa(mx, q, k, batch, mq, mk, causal):
    return (mx and q.ndim == 3 and causal and q.shape[1:] == (8, 128) and k.size(1) == 2
            and 1 <= batch <= 64 and 0 < mq <= 8192 and 0 < mk <= 8192)


def _window(window_size, causal):
    """Canonical inclusive distances in bottom-right coordinates."""
    if type(causal) is not bool:
        raise TypeError("causal must be a bool")
    if (not isinstance(window_size, tuple) or len(window_size) != 2
            or any(type(side) is not int or not -1 <= side < 2**29 for side in window_size)):
        raise ValueError("window_size must be a pair of integer distances in [-1, 2**29)")
    left, right = window_size
    if causal:
        right = 0
    if left == -1 and right == 0:
        return True, (-1, -1)
    return causal or right == 0, (left, right)


def flash_attention(
    q: Tensor, k: Tensor, v: Tensor, *, cu_seqlens_q: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None, max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None, causal: bool = False, scale: float | None = None,
    sink_logit: Tensor | float | None = None, inference_precision: str | None = None,
    plan: FlashAttentionPlan | None = None, window_size: tuple[int, int] = (-1, -1),
) -> Tensor:
    """Apply scaled dot-product attention to dense [B,S,H,D] or packed [T,H,D] BF16 tensors.

    Use rtx.autotune.tune_flash_attention outside compilation to prepare an optional plan.
    Set inference_precision="mxfp8" under no_grad for MXFP8 QK and PV
    from ordinary BF16 inputs. The default preserves existing behavior.
    This opt-in path also accepts window_size=(left, right), inclusive
    around the bottom-right diagonal. -1 means unbounded on that side.
    It does not accept sinks or prequantized operands.

    Q and K may also be BF16-logical MXFP8 tensors produced by the RTX Q/K
    prologue. This path consumes the packed values directly, supports ordinary
    softmax, and returns dense BF16 first-order gradients to the prologue.

    The query head count must be a positive multiple of the KV head count. All
    head widths are 64 or 128 and equal. Causal masking aligns the bottom-right
    corners of each Q/K pair. An entirely masked row returns zero.

    Packed inputs use two same-device int32 prefix sums of shape [B+1], starting
    at zero, nondecreasing and ending at the respective token counts. Optional
    host length bounds must cover the longest sequence on each side. Omitting
    a bound uses the total packed token count. Offset values and individual
    sequence lengths are caller contracts, so the call can run in a CUDA graph.

    Scores are scaled by ``scale`` (default ``1/sqrt(D)``). Passing ``sink_logit=0``
    adds a single zero-logit, zero-value entry to each softmax. A floating tensor
    of shape ``q.shape[:-1]`` supplies a differentiable finite logit per query
    and head, or -inf to disable that sink. Sink arithmetic uses FP32 and the
    returned activation has the shape and BF16 dtype of the query.
    """
    mx, cu_seqlens_q, cu_seqlens_k, batch, max_q, max_k, scale = _normalize(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, scale)
    causal, window = _window(window_size, causal)
    if window != (-1, -1) and inference_precision != "mxfp8":
        raise ValueError("window_size requires MXFP8 inference or rtx.mxfp8_flash_attention for training")
    tile = backward_tile = 0
    if plan is not None:
        if (not isinstance(plan, FlashAttentionPlan) or
                plan.signature != _plan_signature(q, k, v, batch, max_q, max_k, causal, float(scale),
                                                  inference_precision, sink_logit, mx, window)):
            raise ValueError("incompatible FlashAttention plan")
        tile, backward_tile = plan.tile, plan.backward_tile
        if type(tile) is not int or type(backward_tile) is not int:
            raise ValueError("attention tiles must be integer IDs")
        if backward_tile == 3 and not _interleaved_gqa(mx, q, k, batch, max_q, max_k, causal):
            raise ValueError("interleaved backward requires packed causal MXFP8 QK GQA128")
        if backward_tile not in (0, 1, 2, 3) or not 0 <= tile <= (_CUTE_INFERENCE_TILE if inference_precision else 3):
            raise ValueError("invalid attention tile")
        if tile == _CUTE_INFERENCE_TILE and scale <= 0:
            raise ValueError("CuTe MXFP8 inference requires a positive scale")
        if inference_precision is not None and backward_tile:
            raise ValueError("inference has no backward tile")
    if inference_precision is not None:
        if inference_precision != "mxfp8":
            raise ValueError('inference_precision must be None or "mxfp8"')
        if mx or sink_logit is not None:
            raise ValueError("MXFP8 inference requires ordinary BF16 inputs without sinks")
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            raise RuntimeError("MXFP8 inference is forward-only. Use no_grad or inference_mode")
        from ._attention_inference import forward

        return forward(q, k, v, cu_seqlens_q, cu_seqlens_k, max_q, max_k, causal, float(scale), tile, *window)

    # FA4 applies its mask before scaling. Keep masked -inf entries intact
    # also for zero and negative scales; BF16 sign changes are exact.
    if not mx and scale <= 0:
        q = -q if scale < 0 else q * 0.0
        scale = -scale if scale < 0 else 1.0

    if isinstance(sink_logit, Tensor):
        if sink_logit.shape != q.shape[:-1] or sink_logit.device != q.device:
            raise ValueError("sink_logit must have shape q.shape[:-1] on the query device")
        if not sink_logit.is_floating_point():
            raise TypeError("per-query sink_logit must be floating point")
    elif sink_logit is not None:
        if isinstance(sink_logit, bool) or not isinstance(sink_logit, (int, float)) or sink_logit != 0:
            raise ValueError("sink_logit must be None, the scalar 0, or a per-query floating tensor")

    args = (q, k, v, cu_seqlens_q, cu_seqlens_k, max_q, max_k, causal, float(scale))
    if mx:
        if sink_logit is not None:
            raise NotImplementedError("MXFP8 QK attention currently supports ordinary softmax only")
        from ._qk_mxfp8_attention import packed_attention

        return packed_attention(*args, tile, backward_tile)
    if sink_logit is None:
        return _flash_forward(*args, tile, backward_tile)[0]
    sink = sink_logit.float() if isinstance(sink_logit, Tensor) else None
    return _flash_sink_forward(*args, sink, tile, backward_tile)[0]
