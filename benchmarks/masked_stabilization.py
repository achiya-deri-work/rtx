"""One-factor perturbations to the E32 bidirectional masked-byte model."""

from types import MethodType

import torch
from torch.nn import functional as F

from .train_eden_projection import Prenorm


def attend(q, k, v, *, sink):
    """Inputs use [batch, heads, time, channels]. A zero K/V adds exp(0)."""
    if sink:
        k, v = (F.pad(t, (0, 0, 0, 1)) for t in (k, v))
    return F.scaled_dot_product_attention(q, k, v, is_causal=False)


def _sink(attn, x):
    from .tail_fast_rope import Pair

    qkv = attn.qkv_proj(x)
    c, s = attn.rope.values(x.shape[1])
    norm = attn.qk_norm
    w = torch.stack((norm.q_weight, norm.k_weight))
    q, k, v = Pair.apply(qkv, w, c, s, 8)
    y = attend(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), sink=True)
    return attn.out_proj(y.transpose(1, 2).reshape_as(x))


def install_variant(model, variant):
    if variant not in ("tanhnorm", "derf", "dyt", "sink"):
        raise ValueError("Unknown masked-byte intervention")
    for layer in model.layers:
        attn = layer.self_attn
        if attn.causal or attn.qk_norm is None or attn.qk_norm.eps != 1e-6:
            raise ValueError("Expected bidirectional attention with QK RMSNorm")
        if variant == "sink":
            attn.forward = MethodType(_sink, attn)
        else:
            for name in ("input_layernorm", "pre_feedforward_layernorm"):
                setattr(layer, name, Prenorm(getattr(layer, name), variant))
