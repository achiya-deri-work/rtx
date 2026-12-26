"""D512 Muon ablations. Change selected forwards while keeping NVFP4 backward."""

import math
from dataclasses import asdict, dataclass
from unittest.mock import patch

import torch
from torch import nn

from rtx import experimental_situ_eden as eden
from rtx.models import decoder

from . import direct_scale_probe as base
from .muon_mixed_forward import mx
from .train_eden_projection import StackSiTU


@dataclass(frozen=True)
class Policy:
    roles: str = ""
    precision: str = "nv"
    tail: int = 0
    branch: str = "pre"
    fp32: bool = False
    output: str = "standard"

    def __post_init__(self):
        if not 0 <= self.tail <= 4 or self.precision not in ("nv", "mx", "bf16"):
            raise ValueError("Bad tail precision")
        if self.branch not in (
            "pre",
            "unit",
            "sandwich",
            "scale",
        ) or self.output not in ("standard", "strong", "tiny"):
            raise ValueError("Bad residual policy")
        if (
            not set(self.roles) <= set("vod")
            or len(set(self.roles)) != len(self.roles)
            or not (bool(self.roles) == bool(self.tail) == (self.precision != "nv"))
        ):
            raise ValueError(
                "Expected only V, O and down in the last one to four blocks"
            )

    def at(self, layer, depth, role):
        if not 0 <= layer < depth:
            raise ValueError("Bad layer index")
        return (
            self.precision
            if layer >= depth - self.tail and role in self.roles
            else "nv"
        )

    def sigma(self, depth):
        return (
            0.02
            / {
                "standard": math.sqrt(2 * depth),
                "strong": 2 * depth,
                "tiny": 10 * math.sqrt(2 * depth),
            }[self.output]
        )

    def gain(self, depth):
        return 1.0 if self.branch == "unit" else 0.02 / math.sqrt(2 * depth)


@torch.no_grad()
def truncated(tensor, mean, std):
    """Inverse CDF in FP32 with a bound that survives the BF16 cast."""
    if mean != 0 or not std > 0:
        raise ValueError("Expected positive sigma and zero mean")
    limit = math.erf(math.sqrt(2))
    values = torch.empty_like(tensor, dtype=torch.float32).uniform_(-limit, limit)
    values.erfinv_().mul_(std * math.sqrt(2))
    bound = torch.tensor(2 * std, dtype=tensor.dtype)
    if float(bound) > 2 * std:
        bound = torch.nextafter(bound, torch.zeros_like(bound))
    return tensor.copy_(values.clamp_(-float(bound), float(bound)))


def higher(x, w, precision):
    if precision == "mx":
        return mx(x, w)
    if precision == "bf16":
        return nn.functional.linear(x, w)
    raise ValueError(precision)


class TailAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, precision):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        if w.shape[0] == 512:
            return higher(x, w, precision)
        qx, ax, qw, aw, f = base._pack_pair(
            x, w[:1024], x.new_empty(0, dtype=torch.float32), True
        )
        qk = base._gemm(qx, qw, ax, aw, f, "projection_wide")
        return torch.cat((qk, higher(x, w[1024:], precision)), 1)

    @staticmethod
    def backward(ctx, dy):
        dx, dw, *_ = base.Probe.backward(ctx, dy)
        return dx, dw, None


class Linear(nn.Module):
    def __init__(self, source, precision):
        super().__init__()
        self.weight = source.weight
        self.precision = precision
        self.common = False

    def forward(self, x):
        x = x.contiguous()
        if self.common:
            return nn.functional.linear(x, self.weight)
        if self.precision == "nv":
            return base.projection(x, self.weight, mode="base", reserve=False)
        return TailAttention.apply(x.view(-1, 512), self.weight, self.precision).view(
            *x.shape[:-1], self.weight.shape[0]
        )


def unpack_pre(pre):
    # The native gate epilogue stores BF16 pairs in contiguous 8x8 tiles.
    m, n = pre.shape
    return (
        pre.view(m // 8, n // 16, 8, 8, 2)
        .transpose(1, 2)
        .reshape(m, n // 2, 2)
        .unbind(-1)
    )


class TailDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, plan, precision):
        # Same forward operands and stochastic adjoint as _SiTU. Replace only
        # its last GEMM, leaving the saved NVFP4 z and W unchanged for backward.
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.experts = 1
        ctx.dx_panel = 0
        ctx.plan = plan
        ctx.joint_peaks = True
        r, ones, factors = eden._peaks(x, gu, down, 0.5, torch.compiler.is_compiling())
        rg, rd = ones.split((gu.shape[0], down.shape[0]))
        fx, fg, fz, fd = factors.split(1)
        a = (*eden._prepare(x, [fx, r], "linear_native_row"), fx)
        b = (*eden._prepare(gu, [fg, rg], "linear_gu_row"), fg)
        w = (*eden._prepare(down, [fd, rd], "linear_down_row"), fd)
        pre, q, s = eden._mm(
            a, b, plan.gate_warps, "gate_tma_row", r, factors=factors[:2]
        )
        z = (q, s, fz)
        ctx.save_for_backward(r, pre, *a, *b, *w, *z)
        if precision == "nv":
            return eden._mm(
                z, w, plan.gate_warps, k128=plan.down_k128, factors=factors[2:]
            )[0]
        g, u = unpack_pre(pre)
        return higher(decoder.situ_glu(g, u), down, precision)

    @staticmethod
    def backward(ctx, dy):
        dx, dg, dd, *_ = eden._SiTU.backward(ctx, dy)
        return dx, dg, dd, None, None


class MLP(StackSiTU):
    def __init__(self, src, precision):
        super().__init__(src, "fixed")
        self.precision = precision
        self.plan = eden._DenseRotationPlan(**asdict(self.schedule))

    def forward(self, x):
        if self.mode == "bf16" or self.precision == "nv":
            return super().forward(x)
        return TailDown.apply(
            x.view(-1, 512),
            self.source.gate_up_proj.weight,
            self.source.down_proj.weight,
            self.plan,
            self.precision,
        ).view_as(x)


class Branch(nn.Module):
    def __init__(self, policy, depth, device):
        super().__init__()
        self.normalize = policy.branch in ("unit", "sandwich")
        self.weight = (
            nn.Parameter(
                torch.full(
                    (512,), policy.gain(depth), device=device, dtype=torch.float32
                )
            )
            if policy.branch != "pre"
            else None
        )
        self.fp32 = policy.fp32

    def forward(self, y):
        z = y.float()
        if self.normalize:
            z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
        if self.weight is not None:
            z = z * self.weight
        return z if self.fp32 else z.bfloat16()


class InputNorm(decoder.FP32RMSNorm):
    def forward(self, x):
        return super().forward(x).bfloat16()


def build(policy, depth, seed, device="cuda"):
    if depth < policy.tail:
        raise ValueError("Tail exceeds model depth")
    torch.manual_seed(seed)
    cfg = decoder.DecoderConfig(
        vocab_size=257,
        num_layers=depth,
        hidden_size=512,
        intermediate_size=1280,
        num_attention_heads=8,
        mlp_activation="situ",
        embedding_scale=False,
        post_sublayer_norm=False,
    )
    # Scoped to the single-process study. Never inherit torch's absolute bounds.
    with (
        patch.object(nn.init, "trunc_normal_", truncated),
        patch.object(
            decoder.DecoderConfig,
            "residual_initializer_range",
            lambda self, i: policy.sigma(depth),
        ),
    ):
        model = decoder.DecoderOnlyTransformer(cfg, device=device)

    def norm():
        return InputNorm(512, device=device, dtype=torch.bfloat16)

    model.final_norm = norm()
    for i, block in enumerate(model.layers):
        block.input_layernorm = norm()
        block.pre_feedforward_layernorm = norm()
        block.post_attention_layernorm = Branch(policy, depth, device)
        block.post_feedforward_layernorm = Branch(policy, depth, device)
        att = block.self_attn
        if att.qk_norm is None:
            raise ValueError("QK norm required")
        att.qkv_proj = Linear(att.qkv_proj, policy.at(i, depth, "v"))
        att.out_proj = Linear(att.out_proj, policy.at(i, depth, "o"))
        block.mlp = MLP(block.mlp, policy.at(i, depth, "d"))
    return model


def common(model, enabled):
    for block in model.layers:
        block.self_attn.qkv_proj.common = block.self_attn.out_proj.common = enabled
        block.mlp.mode = "bf16" if enabled else "fixed"
