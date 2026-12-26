"""Offline BF16 substitutions on a single forward or backward edge of the D512 model."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import tail_step_states as states

job = states.job
base = job.tail.base
ROLES = ("v", "o", "vo", "qk", "proj", "situ", "all")
MODES = ("fwd", "dx", "dw")
CASES = ("nv", "split_dx", *(f"{r}_{m}" for r in ROLES for m in MODES), "all_both")


def section(role):
    if role == "qk":
        return slice(None, 1024)
    if role == "v":
        return slice(1024, None)
    return slice(None)


class Edge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, role, mode):
        ctx.role = role
        ctx.mode = mode
        y = base.Probe.forward(ctx, x, w, False, False, False)
        if mode in ("fwd", "both"):
            s = section(role)
            y[:, s] = F.linear(x, w)[:, s]
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        role, mode = ctx.role, ctx.mode
        dy = dy.contiguous()
        if mode == "dx" and role in ("qk", "v", "split"):
            # Preserve the full QKV packing, outer scale and draws. Set the
            # packed bytes of the other channels to zero for each partial product.
            u = torch.rand(dy.numel() // 8 + 256, device=dy.device, dtype=torch.float32)
            qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = base._direct_axes(
                dy, u[256:], [x, w]
            )
            dw = base._gemm(qw, xt, aw, xa, fw, "64x128")
            parts = []
            for r in ("qk", "v"):
                s = section(r)
                if role == r:
                    parts.append(dy[:, s].contiguous() @ w[s])
                else:
                    q = qx.clone()
                    if r == "v":
                        q[:, :512].zero_()
                    else:
                        q[:, 512:].zero_()
                    parts.append(base._gemm(q, wt, ax, wa, fx, "plain"))
            dx = parts[0] + parts[1]
        else:
            dx, dw, *_ = base.Probe.backward(ctx, dy)
            if mode in ("dx", "both"):
                dx = dy @ w
            if mode in ("dw", "both"):
                s = section(role)
                dw[s] = (dy.T @ x)[s]
        return dx, dw, None, None


def linear(mod, role, mode, x):
    return Edge.apply(x.contiguous().view(-1, 512), mod.weight, role, mode).view(
        *x.shape[:-1], -1
    )


def high(x, gu, down):
    g, u = F.linear(x, gu).chunk(2, -1)
    return F.linear(job.tail.decoder.situ_glu(g, u), down)


class SiTUEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, plan, mode):
        ctx.mode = mode
        y = job.tail.eden._SiTU.forward(ctx, x, gu, down, 0.5, plan, False, None)
        if mode in ("dx", "dw", "both"):
            ctx.operands = x.detach(), gu.detach(), down.detach()
        return high(x, gu, down) if mode in ("fwd", "both") else y

    @staticmethod
    def backward(ctx, dy):
        dx, dg, dd, *_ = job.tail.eden._SiTU.backward(ctx, dy)
        if ctx.mode in ("dx", "dw", "both"):
            with torch.enable_grad():
                args = [x.requires_grad_() for x in ctx.operands]
                gx, gg, gd = torch.autograd.grad(high(*args), args, dy)
            if ctx.mode != "dw":
                dx = gx
            if ctx.mode != "dx":
                dg, dd = gg, gd
        return dx, dg, dd, None, None


def situ(mod, mode, x):
    return SiTUEdge.apply(
        x.view(-1, 512),
        mod.source.gate_up_proj.weight,
        mod.source.down_proj.weight,
        mod.plan,
        mode,
    ).view_as(x)


@contextmanager
def policy(model, case):
    if case not in CASES:
        raise ValueError(case)
    if case == "nv":
        yield
        return
    role, mode = case.split("_")
    with ExitStack() as stack:
        for block in model.layers:
            a = block.self_attn
            if role in ("qk", "v", "vo", "split", "proj", "all"):
                mod = a.qkv_proj
                fn = partial(linear, mod, "v" if role == "vo" else role, mode)
                stack.enter_context(patch.object(mod, "forward", fn))
            if role in ("o", "vo", "proj", "all"):
                mod = a.out_proj
                stack.enter_context(
                    patch.object(mod, "forward", partial(linear, mod, "o", mode))
                )
            if role in ("situ", "all"):
                mod = block.mlp
                stack.enter_context(
                    patch.object(mod, "forward", partial(situ, mod, mode))
                )
        yield
