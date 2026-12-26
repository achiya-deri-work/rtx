"""Forward-only NVFP4 correction experiments with the original MS-EDEN backward."""

import torch

from .direct_scale_probe import Probe, _gemm, _pack_pair
from .eden_qkv_source import decode

MODES = ("gain", "mean", "weight", "both")


def gain(a, q):
    """Preserve each original row norm. An all-zero decoded row stays zero."""
    original = a.float().square().sum(-1)
    packed = q.float().square().sum(-1)
    return torch.where(packed > 0, (original / packed.clamp_min(1e-30)).sqrt(), 1.0)


def dc(a):
    """Coordinate along the unit constant vector in each 16-vector."""
    return (a.float().view(a.shape[0], -1, 16).sum(-1) * 0.25).bfloat16()


def product(x, w, mode):
    tile = "projection_wide" if w.shape[0] == 1536 else "plain"
    dummy = x.new_empty(0, dtype=torch.float32)
    qx, ax, qw, aw, f = _pack_pair(x, w, dummy, True)
    y = _gemm(qx, qw, ax, aw, f, tile)
    wq = decode(qw, aw, f[1])
    if mode != "weight":
        xq = decode(qx, ax, f[0])
    if mode == "gain":
        return (y.float() * gain(x, xq)[:, None] * gain(w, wq)[None, :]).bfloat16()
    if mode == "mean":
        # Replace only the constant-component contribution to each dot.
        original = dc(x) @ dc(w).T
        packed = dc(xq) @ dc(wq).T
        return (y.float() + (original.float() - packed.float())).bfloat16()
    # A second NVFP4 plane stores the BF16 difference. Omit the smaller
    # residual-residual product so "both" uses a total of three GEMMs.
    rw = w - wq
    if mode == "weight":
        # The X codes are identical to the first pass. Repacking them here
        # permits sharing the original 4/6 encoder without a new pack kernel.
        rx = x
    elif mode == "both":
        rx = x - xq
    else:
        raise ValueError(mode)
    dx, sx, dw, sw, _ = _pack_pair(rx, rw, dummy, True)
    z = y.float() + _gemm(qx, dw, ax, sw, f, tile).float()
    if mode == "both":
        z = z + _gemm(dx, qw, sx, aw, f, tile).float()
    return z.bfloat16()


class Correct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mode):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        return product(x, w, mode)

    @staticmethod
    def backward(ctx, dy):
        dx, dw, *_ = Probe.backward(ctx, dy)
        return dx, dw, None


def projection(x, w, mode):
    if (
        mode not in MODES
        or w.shape not in ((512, 512), (1536, 512))
        or x.shape[-1] != 512
    ):
        raise ValueError("Expected D512 QKV or output projection")
    return Correct.apply(x.reshape(-1, 512), w, mode).view(*x.shape[:-1], w.shape[0])
