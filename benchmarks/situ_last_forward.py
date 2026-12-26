"""Final block MXFP8 attention projection products with NVFP4 adjoints."""

from types import MethodType

import torch

from rtx import experimental_direct_projection as direct
from rtx import fp8

from .situ_h128_rotary import DirectPair
from .situ_rotary_panels import mx_stream
from .tail_thorough import mx_linear


class LastQKV(DirectPair):
    @staticmethod
    def forward(ctx, x, w, norm, c, s, plan):
        ctx.plan = plan[:4]
        ctx.tiles = plan[4]
        proj, qk = mx_stream(x, w, norm, c, s, *plan[0])
        ctx.save_for_backward(proj, norm, c, s, x, w)
        q, k = qk.unbind(0)
        return q, k, proj.view(-1, 512, 3, 12, 64)[:, :, 2]


class LastO(direct._Direct):
    @staticmethod
    def forward(ctx, x, w, prepack, key, dx, dw, parallel):
        if prepack:
            raise ValueError("Expected the original BF16 saved projections")
        ctx.parallel = parallel
        ctx.dx, ctx.dw, ctx.prepack = dx, dw, False
        ctx.save_for_backward(x, w)
        return fp8._run_prequant(x, w, key)


def attention(attn, x):
    norm = attn.qk_norm
    c, s = attn.rope.values(x.shape[1])
    q, k, v = LastQKV.apply(
        x.flatten(0, 1),
        attn.qkv_proj.weight,
        torch.stack((norm.q_weight, norm.k_weight)),
        c,
        s,
        (attn.last_panel, *attn.qkv_proj.plan[1:], attn.qk_tiles),
    )
    y = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    )
    o = attn.out_proj
    return LastO.apply(
        y.transpose(1, 2).reshape(-1, 768), o.weight, False, attn.last_key, *o.plan[1:]
    ).view_as(x)


def install(model, a):
    from .situ_h128_front import _packed_attention

    if (a.batch, a.seq, a.experts, len(model.layers)) != (64, 512, 128, 4):
        raise ValueError("Expected the four-block E128 32K study")
    if any(
        layer.self_attn.forward.__func__ is not _packed_attention
        for layer in model.layers
    ):
        raise ValueError("Expected packed NVFP4 QKV in every block")
    attn = model.layers[-1].self_attn
    attn.last_panel = tuple(a.rotary_panels["mx"])
    cfg, _ = mx_linear(a.tuning["outmx"], 32768, 768, 768)
    attn.last_key = fp8._intern_prequant_config(cfg)
    attn.forward = MethodType(attention, attn)
