"""Numerical reference for a packed hidden activation feeding a BF16 down projection."""
import torch
from torch.nn import functional as F

from benchmarks.train_byte_attention import Block, linear
import rtx


def pack(x):
    blocks = x.float().unflatten(-1, (-1, 32))
    # Ceil to the smallest power of two that fits E4M3's finite range.
    exponent = (blocks.abs().amax(-1) / 448.).log2().ceil().clamp(-126, 127)
    codes = (exponent + 127).to(torch.uint8)
    payload = (blocks * torch.exp2(-exponent).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return payload, codes


def unpack(payload, codes):
    scales = torch.exp2(codes.float() - 127)
    return (payload.float() * scales.unsqueeze(-1)).flatten(-2).bfloat16()


class Down(torch.autograd.Function):
    """Keep only the packed hidden for dW. Gate/up inputs still supply their own derivatives."""
    @staticmethod
    def forward(ctx, hidden, weight, storage):
        ctx.dtype = hidden.dtype
        if storage == "bf16":
            x = hidden.bfloat16()
            ctx.save_for_backward(weight, x, None)
        else:
            if storage not in ("saved", "both"):
                raise ValueError(storage)
            payload, scales = pack(hidden)
            ctx.save_for_backward(weight, payload, scales)
            x = unpack(payload, scales) if storage == "both" else hidden.bfloat16()
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy):
        weight, payload, scales = ctx.saved_tensors
        x = payload if scales is None else unpack(payload, scales)
        return (dy @ weight).to(ctx.dtype), dy.T @ x, None


def gated(gate, up, activation):
    if activation == "gelu":
        return F.gelu(gate) * up  # Preserve the original byte model's arithmetic.
    gate, up = gate.float(), up.float()
    if activation == "silu":
        return F.silu(gate) * up
    if activation == "situ":
        return (4 * (gate / 4).tanh() * gate.sigmoid()) * (25 * (up / 25).tanh())
    raise ValueError(activation)


class StorageBlock(Block):
    def forward(self, x, sin, cos, cu, bound):
        mixed = linear(self.qkv, self.pre(x)).view(len(x), -1, self.head_dim)
        q, k, v = (a.contiguous() for a in mixed.split((8, self.kv_heads, self.kv_heads), dim=1))
        q, k = self.qk(q, k, sin, cos)
        heads = rtx.flash_attention(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                    max_seqlen_q=bound, max_seqlen_k=bound, causal=self.causal)
        x = x + linear(self.proj, heads.flatten(1))
        gate, up = linear(self.up, self.mid(x)).chunk(2, dim=-1)
        hidden = gated(gate, up, self.activation)
        return x + Down.apply(hidden, self.down.weight.bfloat16(), self.storage)


def set_storage(model, activation, storage):
    for block in model.blocks:
        block.__class__ = StorageBlock
        block.activation = activation
        block.storage = storage
