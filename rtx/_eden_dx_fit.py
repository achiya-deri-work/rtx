"""Experimental direct projection variant with a fixed dX fitting policy."""

import torch

from . import experimental_direct_projection as direct
from .experimental_situ_eden import _aligned, _check_buffers, _dual_peaks_fake


def check_policy(dx_fit, weight):
    if dx_fit not in ("standard", "qk", "all"):
        raise ValueError("Expected dx_fit='standard', 'qk' or 'all'")
    if dx_fit == "qk" and (
        weight.ndim != 2
        or weight.shape[0] != 3 * weight.shape[1]
        or weight.shape[1] % 128
    ):
        raise ValueError(
            "QK fitting requires contiguous QKV bands of equal width [3D,D] with D aligned to 128"
        )


@torch.library.custom_op(
    "rtx_experimental::fit_dx_axes", mutates_args=(), device_types="cuda"
)
def _axes(
    y: torch.Tensor,
    u: torch.Tensor,
    sources: list[torch.Tensor],
    qk: bool,
    index: int = -1,
) -> list[torch.Tensor]:
    from .fp4 import _check_sm12x
    from .kernels.eden_direct import RoundAxes, RoundBoth
    from .kernels.eden_dx_fit import InputGradient
    from .kernels.mxfp8_saved import launch
    from .kernels.situ_eden import prepare

    _check_sm12x(y.device)
    m, n = y.shape
    _aligned(m, n)
    if qk and (n % 384 or (sources and n != 3 * sources[0].shape[1])):
        raise ValueError("Expected three equal aligned QKV bands")
    if index < -1:
        raise ValueError("Invalid seed index")
    seeded = index >= 0
    if seeded:
        from .experimental_dense_inductor import _key

        u = _key(u, index, y.device)
    uniform_spec = ((2,), torch.int32) if seeded else ((m * n // 8,), torch.float32)
    _check_buffers(y.device, [y, u], [(y.shape, torch.bfloat16), uniform_spec])
    if sources:
        x, w = sources
        d = x.shape[1]
        _aligned(m, n, d)
        _check_buffers(
            y.device, sources, [((m, d), torch.bfloat16), ((n, d), torch.bfloat16)]
        )
    dummy = y.new_empty(128, dtype=torch.float32) if seeded else u[:128]
    qx, tx, qw, tw, peaks = _dual_peaks_fake(y, dummy, dummy)
    partial = peaks.new_empty(2 * (m * n // 4096))
    launch(
        InputGradient(True, False, n // 384 if qk else 0),
        m,
        n,
        y if y.data_ptr() % 16 == 0 else y.clone(),
        dummy,
        dummy,
        qx,
        tx,
        qw,
        tw,
        partial,
        peaks,
    )
    _, ax, _, aw, fx, fw, *extra = direct._axes_fake(y, dummy, sources)
    left, right = (prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    if seeded:
        from .kernels.situ_e32 import Seeded

        # The original uniform tail followed two reserved 128-value vectors.
        rounding = RoundBoth(Seeded(left, 256), Seeded(right, 256 + tx.numel()))
        draws = (u, u)
    else:
        rounding = RoundBoth(left, right)
        draws = (u if u.data_ptr() % 16 == 0 else u.clone()).chunk(2)
    args = (tx, tw, *peaks.split(1), *draws, ax, aw, fx, fw)
    if sources:
        x, w = (t if t.data_ptr() % 32 == 0 else t.clone() for t in sources)
        launch(RoundAxes(rounding), m, d, x, w, *extra, *args)
    else:
        launch(rounding, m, n, *args)
    return [qx, ax, qw, aw, fx, fw, *extra]


@_axes.register_fake
def _fake(y, u, sources, qk, index=-1):
    return direct._axes_fake(y, y.new_empty(0, dtype=torch.float32), sources)


class _Fit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, prepack, fwd, dx, dw, parallel, qk):
        ctx.qk = qk
        return direct._Direct.forward(ctx, x, w, prepack, fwd, dx, dw, parallel)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, y):
        # Reserve the original two RHT sign vectors in the RNG stream.
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        saved = ctx.saved_tensors
        qx, ax, qw, aw, fx, fw, *extra = _axes(
            y.contiguous(), draws[256:], [] if ctx.prepack else list(saved), ctx.qk
        )
        xt, xa, wt, wa = saved if ctx.prepack else extra
        if ctx.parallel != "serial" and all(ctx.needs_input_grad[:2]):
            dx, dw = direct._direct_products(
                [qx, wt, ax, wa, fx],
                [qw, xt, aw, xa, fw],
                ctx.dx,
                ctx.dw,
                ctx.parallel == "dx_first",
            )
        else:
            dx = (
                direct._gemm(qx, wt, ax, wa, fx, ctx.dx)
                if ctx.needs_input_grad[0]
                else None
            )
            dw = (
                direct._gemm(qw, xt, aw, xa, fw, ctx.dw)
                if ctx.needs_input_grad[1]
                else None
            )
        return dx, dw, None, None, None, None, None, None


def project(
    x,
    weight,
    *,
    dx_fit,
    prepack=False,
    fwd="plain",
    dx="plain",
    dw="64x128",
    parallel="serial",
):
    """Internal entry for the module and the tuner's legal schedules."""
    if (
        x.ndim < 2
        or weight.ndim != 2
        or x.shape[-1] != weight.shape[1]
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or x.device != weight.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or min(*x.shape, *weight.shape) < 1
    ):
        raise ValueError("Expected contiguous BF16 input and compatible weight")
    check_policy(dx_fit, weight)
    if dx_fit == "standard":
        raise ValueError("Use direct_projection for standard fitting")
    n, d = weight.shape
    a = x.view(-1, d)
    _aligned(a.shape[0], n, d)
    return _Fit.apply(a, weight, prepack, fwd, dx, dw, parallel, dx_fit == "qk").view(
        *x.shape[:-1], n
    )
