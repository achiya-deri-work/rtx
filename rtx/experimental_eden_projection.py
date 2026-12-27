"""Training-only BF16 boundary projections with saved 4/6 operands and RHT16."""

import torch

from .experimental_situ_eden import (
    _DW_TILES,
    _backward_mm,
    _DenseRotationPlan,
    _dual_gradient,
    _dual_peaks,
    _gradient_peaks,
    _join_pair,
    _mm,
    _prepare,
)


def _operand(t):
    outer = t.abs().amax().float().clamp_min(1e-20).reshape(1) / 1536
    r = t.new_ones(t.shape[0], dtype=torch.float32)
    return (*_prepare(t, [outer, r], "linear_native_row"), outer)


@torch.library.custom_op(
    "rtx_experimental::eden_projection_pack", mutates_args=(), device_types="cuda"
)
def _pack_pair(
    x: torch.Tensor, w: torch.Tensor, f: torch.Tensor, fixed: bool
) -> list[torch.Tensor]:
    from .experimental_situ_eden import _aligned, _check_buffers
    from .fp4 import _check_sm12x
    from .kernels.eden_projection import PairPack
    from .kernels.mxfp8_saved import launch

    _check_sm12x(x.device)
    m, d = x.shape
    n = w.shape[0]
    _aligned(m, n, d)
    _check_buffers(
        x.device,
        [x, w, f],
        [
            ((m, d), torch.bfloat16),
            ((n, d), torch.bfloat16),
            ((0 if fixed else 2,), torch.float32),
        ],
    )
    x, w = (v if v.data_ptr() % 16 == 0 else v.clone() for v in (x, w))
    out = _pack_pair_fake(x, w, f, fixed)
    launch(PairPack(d, fixed), m, n, x, w, out[-1] if fixed else f, *out[:4])
    return out


@_pack_pair.register_fake
def _pack_pair_fake(x, w, f, fixed):
    from .experimental_situ_eden import _alloc

    return [*_alloc(x, *x.shape), *_alloc(w, *w.shape), f.new_empty(2 if fixed else 0)]


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, w, k128, packing, joint_dy, dw_tile, join, fused_peaks, wide_store
    ):
        ctx.fused_peaks = fused_peaks
        ctx.join = join
        ctx.dw_tile = dw_tile
        ctx.joint_dy = joint_dy
        if isinstance(packing, tuple):
            from ._frozen_eden import _fixed_operand
            qx, sx, outer = _fixed_operand(x, False)
            fixed = True
            a, b = (qx, sx, outer[:1]), (*packing, outer[1:])
        elif packing == "separate":
            a, b = _operand(x), _operand(w)
        else:
            fixed = packing == "fixed"
            f = (
                x.new_empty(0, dtype=torch.float32)
                if fixed
                else torch.stack((x.abs().amax(), w.abs().amax()))
                .float()
                .clamp_min(1e-20)
                / 1536
            )
            qx, sx, qw, sw, outer = _pack_pair(x, w, f, fixed)
            fx, fw = (outer if fixed else f).split(1)
            a, b = (qx, sx, fx), (qw, sw, fw)
        ctx.save_for_backward(*a, *b)
        ctx.k128 = k128
        return _mm(
            a,
            b,
            16,
            mode="projection_wide" if wide_store else "plain",
            k128=k128,
            factors=None if packing == "separate" else (outer if fixed else f),
        )[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        a = ctx.saved_tensors[:3]
        b = ctx.saved_tensors[3:]
        dy = dy.contiguous()
        nx, nw = ctx.needs_input_grad[:2]
        count = dy.numel() // 16
        total = 256 + count * (nx + nw)
        draws = torch.rand(total, device=dy.device, dtype=torch.float32)
        coins, rx, rw = draws.split((256, count if nx else 0, count if nw else 0))
        sx, sw = coins.view(2, 128).unbind()
        p = _DenseRotationPlan(
            joint_round=True, batch_draws=True, pack_scales=True, dw_k128=ctx.k128
        )
        mx = mw = None
        if nx and nw and ctx.joint_dy:
            if ctx.fused_peaks:
                qx, tx, qw, tw, peaks = _dual_peaks(dy, sx, sw)
                mx, mw = peaks.split(1)
            else:
                qx, tx, qw, tw = _dual_gradient(dy, sx, sw)
            gx, gw = (qx, tx), (qw, tw)
        else:
            gx = _prepare(dy, [sx], "dx", rotation_size=16) if nx else None
            gw = _prepare(dy, [sw], "dw", 32, 16, rotation_size=16) if nw else None
        if nx and nw and mx is None:
            mx, mw = _gradient_peaks(gx[1], gw[1]).split(1)
        dx_ready = dw_ready = None
        if nx and nw and ctx.join:
            pair = _join_pair(
                [*b, sx, gx[1], mx, rx.view_as(gx[1])],
                [*a, sw, gw[1], mw, rw.view_as(gw[1])],
                1,
                "projection",
                "16x16",
                "32x16",
            )
            dx_ready, dw_ready = pair[:4], pair[4:]
        dx = (
            _backward_mm(
                gx, b, sx, "partner_z", rx, p, "16x16", maximum=mx, prepared=dx_ready
            )[0]
            if nx
            else None
        )
        dw = (
            _backward_mm(
                gw,
                a,
                sw,
                "partner_z",
                rw,
                p,
                "32x16",
                ctx.dw_tile or "plain",
                maximum=mw,
                prepared=dw_ready,
            )[0]
            if nw
            else None
        )
        return dx, dw, None, None, None, None, None, None, None


def eden_projection(
    x,
    weight,
    *,
    k128=False,
    packing="separate",
    joint_dy=False,
    dw_tile="",
    join=False,
    fused_peaks=False,
    wide_store=False,
):
    """Experimental aligned QKV or output projection with packed forward saves.

    joint_dy shares the input gradient read across both RHT16 orientations.
    dw_tile overrides the weight-gradient tile on underfilled grids.
    join packs both backward partners in one launch.
    fused_peaks reduces warp maxima directly from the joint gradient pack.
    wide_store uses independent 64x64 stores only in the K256 forward.
    Selects a 4 or 6 grid per row block of 16. Stochastic MS-EDEN and
    paired RHT16 operate on the decoded forward operands in backward.
    Joint uses current maxima. Fixed replaces the two outer scales with
    2^-7 for X and 2^-10 for W. Outliers can clip under this policy.
    """
    if type(fused_peaks) is not bool or (fused_peaks and not joint_dy):
        raise ValueError("Fused peaks require joint_dy")
    if type(dw_tile) is not str or (dw_tile and dw_tile not in _DW_TILES):
        raise ValueError("Expected a supported dW tile")
    if packing not in ("separate", "joint", "fixed"):
        raise ValueError("Invalid packing policy")
    if (
        x.ndim < 2
        or weight.ndim != 2
        or x.shape[-1] != weight.shape[1]
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or weight.device != x.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or type(k128) is not bool
        or type(join) is not bool
        or type(joint_dy) is not bool
    ):
        raise ValueError("Expected contiguous BF16 inputs and a compatible matrix")
    if min(*x.shape, *weight.shape) < 1:
        raise ValueError("Expected positive dimensions")
    a = x.view(-1, x.shape[-1])
    m, k = a.shape
    n = weight.shape[0]
    if m % 128 or n % 128 or k % 128 or max(m * k, n * k, m * n) >= 2**31:
        raise ValueError("Expected 128-aligned projection and 32-bit indexing")
    if type(wide_store) is not bool or (wide_store and (k128 or k % 256)):
        raise ValueError("Wide stores require a K256 projection")
    return _Projection.apply(
        a, weight, k128, packing, joint_dy, dw_tile, join, fused_peaks, wide_store
    ).view(*x.shape[:-1], n)
