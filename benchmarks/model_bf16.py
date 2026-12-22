"""Compiled BF16 control for the transformer workload matrix."""

import torch
from torch.nn import functional as F

from .model_autotune import Block


class BF16Block(Block):
    """Share the calibrated discrete router. All expert products use torch.bmm."""

    def __init__(self, spec, tuned):
        super().__init__(spec, mode="off", cache=None, policy=None, backend="bf16", device="cuda")
        self.spec = spec
        self.load_state_dict(tuned.state_dict())
        if spec.experts:
            self.ffn.router = tuned.ffn.router

    def attention(self, x, tables):
        a = self.attn
        d = self.spec.width // self.spec.heads
        weights = torch.cat((a.q_proj.weight, a.k_proj.weight, a.v_proj.weight))
        packed = F.linear(x, weights).view(x.size(0), -1, d)
        q, k, v = packed.split((self.spec.heads, self.spec.kv, self.spec.kv), dim=1)
        sin, cos = tables["sin"][:, None], tables["cos"][:, None]

        def rotate(t, w):
            z = F.rms_norm(t.float(), (d,), w.flatten(), eps=a.eps)
            lo, hi = z.chunk(2, dim=-1)
            return torch.cat((lo * cos - hi * sin, hi * cos + lo * sin), dim=-1)

        q = (rotate(q, a.qk_weight[0]) * a.log_gain.exp().view(1, -1, 1)).bfloat16()
        k = rotate(k, a.qk_weight[1]).bfloat16()

        def attend(q, k, v, length):
            def heads(t):
                return t.unflatten(0, (-1, length)).transpose(1, 2)

            result = F.scaled_dot_product_attention(
                heads(q),
                heads(k),
                heads(v),
                is_causal=self.spec.causal,
                enable_gqa=self.spec.kv != self.spec.heads,
            )
            return result.transpose(1, 2).reshape(-1, self.spec.width)

        lengths = self.spec.lengths
        if min(lengths) == max(lengths):
            out = attend(q, k, v, lengths[0])
        else:
            out = torch.cat(
                [
                    attend(qi, ki, vi, n)
                    for qi, ki, vi, n in zip(
                        q.split(lengths), k.split(lengths), v.split(lengths), lengths
                    )
                ]
            )
        return a.out_proj(out)

    def forward(self, x, tables):
        x = x + self.attention(self.pre(x.float()).bfloat16(), tables)
        z = self.mid(x.float()).bfloat16()
        if self.spec.experts:
            return x + self.ffn(z)
        gate, up = F.linear(z, self.ffn.gate_up_weight).float().chunk(2, dim=-1)
        return x + F.linear((F.silu(gate) * up).bfloat16(), self.ffn.down_weight)
