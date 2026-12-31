"""Opt-in providers for PyTorch's FlashAttention dispatcher on SM120."""

import math
from dataclasses import dataclass
from functools import partial

import torch
from torch.nn import attention as registry

from . import attention

__all__ = ["register_flash_attention_impls"]


def _eligible(q, k, v, cu_q, cu_k, nq, nk, dropout, causal, scale, *, dense):
    if dropout or (scale is not None and (scale <= 0 or not math.isfinite(scale))):
        return False
    rank = 4 if dense else 3
    if any(x.is_nested or x.ndim != rank or x.dtype != torch.bfloat16 or x.device != q.device
           or x.stride(-1) != 1 or not x.numel() or x.numel() >= 2**31 for x in (q, k, v)):
        return False
    if k.shape != v.shape or q.size(-1) not in (64, 128) or k.size(-1) != q.size(-1):
        return False
    if dense:
        # SDPA uses upper-left causal alignment. RTX uses bottom-right.
        if (cu_q is not None or cu_k is not None or q.size(0) != k.size(0) or q.size(0) > 65535
                or nq != q.size(2) or nk != k.size(2) or (causal and nq != nk)):
            return False
    else:
        if any(cu is None or cu.ndim != 1 or cu.dtype != torch.int32 or cu.device != q.device
               or not cu.is_contiguous() for cu in (cu_q, cu_k)):
            return False
        if cu_q.shape != cu_k.shape or cu_q.numel() < 2 or cu_q.numel() > 65536:
            return False
        batch = cu_q.numel() - 1
        if nq * batch < q.size(0) or nk * batch < k.size(0):
            return False
    # MXFP8 launches two KV packing blocks per head on the grid's y axis.
    return (1 < nq < 2**31 and 0 < nk < 2**31 and q.size(1) <= 65535 and 2 * k.size(1) <= 65535
            and q.size(1) % k.size(1) == 0
            and torch.cuda.get_device_capability(q.device) == (12, 0))


def _layout(x, dense):
    return x.transpose(1, 2) if dense else x


def _result(x, like, dense):
    # Match ATen's empty_like meta contract, including under Inductor.
    x = _layout(x, dense)
    return x if x.stride() == like.stride() else torch.empty_like(like).copy_(x)


def _forward(mx_tile, query, key, value, cu_q, cu_k, nq, nk, causal, scale, window=(-1, -1)):
    dense = cu_q is None
    q, k, v = (_layout(x, dense) for x in (query, key, value))
    scale = q.size(-1) ** -0.5 if scale is None else scale
    args = (q, k, v, cu_q, cu_k, nq, nk, causal, scale)
    if mx_tile is not None and torch.is_inference_mode_enabled():
        from ._attention_inference import _launch

        with torch.cuda.device(q.device):
            lse = q.new_empty(attention._lse_shape(q), dtype=torch.float32)
            out = _launch(*args, lse=lse, tile=mx_tile, window=window)
    else:
        out, lse = attention._flash_forward(*args)
    return _result(out, query, dense), lse


def _aux(q):
    # Dropout and debug masks always go to the original CUDA implementation.
    return (q.new_zeros((2,), dtype=torch.uint64), q.new_zeros((), dtype=torch.uint64),
            q.new_empty((0,)))


def _sdpa(mx_tile, query, key, value, dropout_p=0., is_causal=False, return_debug_mask=False, *, scale=None):
    if return_debug_mask or query.is_nested or key.is_nested or query.ndim != 4 or key.ndim != 4:
        return NotImplemented
    nq, nk = query.size(2), key.size(2)
    args = (query, key, value, None, None, nq, nk)
    if not _eligible(*args, dropout_p, is_causal, scale, dense=True):
        return NotImplemented
    out, lse = _forward(mx_tile, *args, is_causal, scale)
    return out, lse, None, None, nq, nk, *_aux(query)


def _full_window(causal, left, right):
    return left in (None, -1) and (right in (None, -1) or (causal and right == 0))


def _varlen(mx_tile, query, key, value, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal,
            return_debug_mask, *, scale=None, window_size_left=None, window_size_right=None,
            seqused_k=None, alibi_slopes=None, block_table=None, num_splits=None, out=None):
    window = (-1, -1)
    if not _full_window(is_causal, window_size_left, window_size_right):
        if mx_tile is None or not torch.is_inference_mode_enabled():
            return NotImplemented
        sides = tuple(-1 if x is None else x for x in (window_size_left, window_size_right))
        if any(type(x) is not int or not -1 <= x < 2**29 for x in sides):
            return NotImplemented
        is_causal, window = attention._window(sides, is_causal)
    if (return_debug_mask
            or any(x is not None for x in (seqused_k, alibi_slopes, block_table, num_splits))):
        return NotImplemented
    args = query, key, value, cum_seq_q, cum_seq_k, max_q, max_k
    if not _eligible(*args, dropout_p, is_causal, scale, dense=False):
        return NotImplemented
    if out is not None and (out.shape != query.shape or out.device != query.device
                            or out.dtype != query.dtype or out.stride(-1) != 1):
        return NotImplemented
    result, lse = _forward(mx_tile, *args, is_causal, scale, window)
    if out is not None:
        out.copy_(result)
        return lse
    return result, lse, *_aux(query)


def _varlen_out(mx_tile, out, *args, **kwargs):
    return _varlen(mx_tile, *args, out=out, **kwargs)


def _backward(dense, grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k,
              max_q, max_k, dropout_p, is_causal, seed, offset, *, scale=None,
              window_size_left=None, window_size_right=None):
    if not _full_window(is_causal, window_size_left, window_size_right):
        return NotImplemented
    if not _eligible(query, key, value, cum_seq_q, cum_seq_k, max_q, max_k,
                     dropout_p, is_causal, scale, dense=dense):
        return NotImplemented
    q, k, v, o, do = (_layout(x, dense) for x in (query, key, value, out, grad_out))
    scale = q.size(-1) ** -0.5 if scale is None else scale
    grads = attention._flash_backward(q, k, v, o, do, logsumexp, cum_seq_q, cum_seq_k,
                                      max_q, max_k, is_causal, scale, None)
    return tuple(_result(g, x, dense) for g, x in zip(grads, (query, key, value)))


def _override(impl, original):
    def dispatch(keys, *args, **kwargs):
        result = impl(*args, **kwargs)
        if result is NotImplemented:
            # Calling the ATen op by name here would recurse into this override.
            return original.call_boxed(keys, *args, **kwargs)
        return result
    return dispatch


@dataclass
class _Handle:
    library: torch.library.Library | None

    def remove(self):
        self.library = None


def _activate(mx_tile):
    ops = {
        "_scaled_dot_product_flash_attention": partial(_sdpa, mx_tile),
        "_scaled_dot_product_flash_attention_backward": partial(_backward, True),
        "_flash_attention_forward": partial(_varlen, mx_tile),
        "_flash_attention_forward_no_dropout_inplace": partial(_varlen_out, mx_tile),
        "_flash_attention_backward": partial(_backward, False),
    }
    originals = {name: torch.library.get_kernel("aten::" + name, "CUDA") for name in ops}
    library = torch.library.Library("aten", "IMPL", "CUDA")
    for name, impl in ops.items():
        library.impl(name, _override(impl, originals[name]), with_keyset=True)
    return _Handle(library)


_registered = False


def register_flash_attention_impls() -> None:
    """Register the BF16, automatic MXFP8 and CuTe MXFP8 providers without activating them."""
    global _registered
    if _registered:
        return
    providers = {"RTX": None, "RTX_MXFP8": 0, "RTX_MXFP8_CUTE": attention._CUTE_INFERENCE_TILE}
    collisions = providers.keys() & set(registry.list_flash_attention_impls())
    if collisions:
        raise RuntimeError(f"FlashAttention provider names already registered: {sorted(collisions)}")
    for name, mx_tile in providers.items():
        registry.register_flash_attention_impl(name, register_fn=partial(_activate, mx_tile))
    _registered = True
