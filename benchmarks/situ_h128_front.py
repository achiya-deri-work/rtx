"""Optional tied byte lookup and paired D64 QK RMSNorm / RoPE for H128 studies."""

from dataclasses import replace
from types import MethodType

import torch

from rtx import mxfp8_flash_attention

from .d512_embedding import FloatLookup, Lookup
from .tail_fast_rope import Pair, core


def _lookup(emb, ids):
    return Lookup.apply(ids, emb.weight, 1, 32)


def _float_lookup(emb, ids):
    return FloatLookup.apply(ids, emb.weight, 1, 32)


def _aligned_logits(head, x):
    # Keep only the 257 real classes in softmax, loss, metrics and the optimizer.
    weight = torch.nn.functional.pad(head.weight, (0, 0, 0, 15))
    return torch.nn.functional.linear(x, weight)[..., :257]


def align_head(model):
    head = model.lm_head
    if (
        head.weight is not model.embed_tokens.weight
        or head.weight.size(0) != 257
        or head.bias is not None
        or head.weight.dtype != torch.bfloat16
    ):
        raise ValueError("Expected a tied 257-class BF16 head")
    head.forward = MethodType(_aligned_logits, head)


def _attention(attn, x):
    norm = attn.qk_norm
    c, s = attn.rope.values(x.shape[1])
    y = core(
        attn.qkv_proj(x),
        norm.q_weight,
        norm.k_weight,
        c,
        s,
        norm.eps,
        rows=8,
        causal=getattr(attn, "causal", True),
    )
    return attn.out_proj(y)


def _mx_attention(attn, x):
    norm = attn.qk_norm
    c, s = attn.rope.values(x.shape[1])
    q, k, v = Pair.apply(
        attn.qkv_proj(x), torch.stack((norm.q_weight, norm.k_weight)), c, s, 8
    )
    y = mxfp8_flash_attention(
        q.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        cu_seqlens_q=attn.offsets,
        max_seqlen_q=x.shape[1],
        causal=True,
        plan=attn.attention_plan,
    )
    return attn.out_proj(y.view_as(x))


def _project_attention(attn, x, q, k, v):
    y = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=getattr(attn, "causal", True),
    )
    return attn.out_proj(y.transpose(1, 2).reshape_as(x))


def _packed_attention(attn, x):
    from .situ_h128_rotary import DirectPair

    norm = attn.qk_norm
    c, s = attn.rope.values(x.shape[1])
    q, k, v = DirectPair.apply(
        x.flatten(0, 1),
        attn.qkv_proj.weight,
        torch.stack((norm.q_weight, norm.k_weight)),
        c,
        s,
        (*attn.qkv_proj.plan, getattr(attn, "qk_tiles", 1)),
    )
    return _project_attention(attn, x, q, k, v)


def _panel_attention(attn, x):
    from .situ_rotary_panels import MXPair

    norm = attn.qk_norm
    c, s = attn.rope.values(x.shape[1])
    q, k, v = MXPair.apply(
        x.flatten(0, 1),
        attn.qkv_proj.weight,
        torch.stack((norm.q_weight, norm.k_weight)),
        c,
        s,
        attn.rotary_panel,
        attn.qkv_proj.b,
    )
    return _project_attention(attn, x, q, k, v)


def install_rotary_panels(model, arm, plans):
    for layer in model.layers:
        attn = layer.self_attn
        if arm == "mx":
            attn.rotary_panel = tuple(plans["mx"])
            attn.forward = MethodType(_panel_attention, attn)
        else:
            proj = attn.qkv_proj
            proj.plan = (tuple(plans["nv"]), *proj.plan[1:])


def install_core(model, batch, seq, plan, *, packed_grad=False):
    """Share interleaved D64 QK processing and use a zero-copy V view."""
    limit = 64 if plan is not None else 128
    if seq != 512 or not 1 <= batch <= limit:
        raise ValueError(f"Expected 1-{limit} complete 512-token sequences")
    install(model, "paired")
    if plan is None and not packed_grad:
        return
    if plan is not None:
        if packed_grad:
            raise ValueError("Test the packed backward with the BF16 control first")
        offsets = (
            torch.arange(
                batch + 1, dtype=torch.int32, device=model.embed_tokens.weight.device
            )
            * seq
        )
    for layer in model.layers:
        attn = layer.self_attn
        if attn.qk_norm.eps != 1e-6:
            raise ValueError("Expected the decoder's fixed QK epsilon")
        if packed_grad:
            attn.forward = MethodType(_packed_attention, attn)
            continue
        attn.register_buffer("offsets", offsets, persistent=False)
        attn.attention_plan = plan
        attn.forward = MethodType(_mx_attention, attn)


def install(model, mode):
    if mode not in ("ordered", "paired", "both", "ordered_fp32"):
        raise ValueError("Unknown byte decoder variant")
    if mode in ("ordered", "both", "ordered_fp32"):
        emb = model.embed_tokens
        if (
            emb.weight.shape[0] != 257
            or emb.weight.shape[1] not in (768, 1024)
            or model.lm_head.weight is not emb.weight
            or emb.padding_idx is not None
            or emb.sparse
            or emb.scale_grad_by_freq
            or emb.max_norm is not None
        ):
            raise ValueError("Expected a tied byte embedding")
        emb.forward = MethodType(
            _float_lookup if mode == "ordered_fp32" else _lookup, emb
        )
    if mode in ("paired", "both"):
        for layer in model.layers:
            attn = layer.self_attn
            if attn.attention_dropout or attn.head_dim != 64 or attn.qk_norm is None:
                raise ValueError("Expected D64 QK norm without dropout")
            attn.forward = MethodType(_attention, attn)


def apply_schedule(model, arm, plans, tokens, *, projection_arm=None):
    from .tail_thorough import mx_linear

    for layer in model.layers:
        bank = layer.mlp
        if arm == "mx":
            bank.shared_gate_tile = plans["sharedmx"]
        else:
            bank.shared_schedule = replace(bank.shared_schedule, **plans["sharednv"])
        for role in ("qkv", "out"):
            linear = getattr(layer.self_attn, role + "_proj")
            if (projection_arm or arm) == "mx":
                linear.f, linear.b = mx_linear(
                    plans[role + "mx"], tokens, *linear.weight.shape
                )
            else:
                linear.plan = tuple(plans[role + "nv"])


def _prepacked_block(layer, x):
    from . import d512_rotary, tail_prenorm_dw

    attn = layer.self_attn
    proj = attn.qkv_proj
    norm = attn.qk_norm
    c, s = attn.rope.values(x.shape[1])
    g = layer.input_layernorm.weight
    if layer.mx_qkv:
        projected = tail_prenorm_dw.project(x, g, proj.weight, 1, layer.early_columns)
        y = core(projected, norm.q_weight, norm.k_weight, c, s, norm.eps, rows=8)
    else:
        q, k, v = d512_rotary.QKV.apply(
            x.flatten(0, 1),
            g,
            proj.weight,
            torch.stack((norm.q_weight, norm.k_weight)),
            c,
            s,
            (*proj.plan, layer.early_columns),
        )
        y = (
            torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            )
            .transpose(1, 2)
            .reshape_as(x)
        )
    branch = layer.post_attention_layernorm(attn.out_proj(y))
    if layer.fused_skip:
        from .situ_h128_residual import Residual

        x, normalized = Residual.apply(
            x, branch, layer.pre_feedforward_layernorm.weight, 8
        )
    else:
        x = x + branch
        normalized = layer.pre_feedforward_layernorm(x)
    z = layer.mlp(normalized)
    return x + layer.post_feedforward_layernorm(z)


def install_prenorm(model, arm, mode, tokens):
    from .tail_prenorm import shared_schedules

    if mode not in ("early", "regen", "residual") or arm not in ("mx", "publish"):
        raise ValueError("Expected a matched H128 precision comparison")
    for layer in model.layers:
        proj = layer.self_attn.qkv_proj
        if (
            layer.input_layernorm.eps != 1e-6
            or layer.pre_feedforward_layernorm.eps != 1e-6
            or layer.self_attn.qk_norm.eps != 1e-6
            or proj.weight.shape[1] not in (768, 1024)
        ):
            raise ValueError("Expected an H128 decoder with fixed epsilon")
        if arm == "mx" and (proj.f, proj.b) != shared_schedules(
            1, tokens, *proj.weight.shape
        ):
            raise ValueError("MXFP8 prenorm requires the screened QKV schedules")
        if arm == "publish" and proj.plan[-1] not in ("dw_first", "dx_first"):
            raise ValueError("Expected parallel QKV gradients")
        layer.mx_qkv = arm == "mx"
        layer.early_columns = mode == "early"
        layer.fused_skip = mode == "residual"
        layer.forward = MethodType(_prepacked_block, layer)
