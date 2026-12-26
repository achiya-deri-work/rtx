"""Ordered input embedding gradient for tied masked-byte encoders."""

from types import MethodType

import torch
from torch import Tensor

from rtx.kernels.mxfp8_saved import launch

from .d512_embedding import Ordered
from .e32_masked import MASK


@torch.library.custom_op(
    "rtx_experimental::masked_embedding_dw", mutates_args=(), device_types="cuda"
)
def _reduce(dy: Tensor, order: Tensor, bounds: Tensor) -> Tensor:
    if (
        dy.ndim != 2
        or dy.shape[1] not in (512, 768, 1024)
        or not 0 < dy.numel() < 2**31
        or dy.dtype not in (torch.float32, torch.bfloat16)
        or order.shape != (dy.shape[0],)
        or bounds.shape != (MASK + 2,)
        or any(t.dtype != torch.int32 or t.device != dy.device for t in (order, bounds))
        or any(not t.is_contiguous() for t in (dy, order, bounds))
    ):
        raise ValueError("Expected aligned token gradients and int32 segments")
    out = _fake(dy, order, bounds)
    with torch.cuda.device(dy.device):
        launch(
            Ordered(dy.shape[1], 1, 32, MASK + 1),
            dy.shape[0],
            dy.shape[1],
            dy,
            order,
            bounds,
            out,
        )
    return out


@_reduce.register_fake
def _fake(dy, order, bounds):
    return dy.new_empty((MASK + 1, dy.shape[-1]), dtype=torch.bfloat16)


class MaskedLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, weight):
        ctx.save_for_backward(ids)
        return torch.nn.functional.embedding(ids, weight)

    @staticmethod
    def backward(ctx, dy):
        (ids,) = ctx.saved_tensors
        keys, order = ids.flatten().int().sort(stable=True)
        bounds = torch.searchsorted(
            keys,
            torch.arange(MASK + 2, device=dy.device, dtype=torch.int32),
            out_int32=True,
        )
        # Match the FP32 producer boundary of deterministic Inductor index_put.
        return None, _reduce(
            dy.float().flatten(0, -2).contiguous(), order.int(), bounds
        )


def lookup(emb, ids):
    return MaskedLookup.apply(ids, emb.weight)


def install(model):
    emb = model.embed_tokens
    if (
        emb.weight is not model.lm_head.weight
        or emb.weight.shape[0] != MASK + 1
        or emb.weight.dtype != torch.bfloat16
        or emb.weight.shape[1] not in (512, 768, 1024)
        or emb.max_norm is not None
        or emb.sparse
        or emb.scale_grad_by_freq
        or emb.padding_idx is not None
    ):
        raise ValueError("Expected a tied masked-byte embedding")
    emb.forward = MethodType(lookup, emb)
