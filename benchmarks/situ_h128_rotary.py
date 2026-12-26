"""Direct projections with a paired inverse RoPE and MS-EDEN backward."""

import torch

from rtx import experimental_direct_projection as direct
from rtx.kernels.eden_direct import RoundAxes, RoundBoth
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare

from . import d512_rotary as rotary


@torch.library.custom_op(
    "rtx_experimental::h128_rotary_axes", mutates_args=(), device_types="cuda"
)
def axes(
    proj: torch.Tensor,
    norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    tiles: int = 1,
) -> list[torch.Tensor]:
    m, d = x.shape
    n = 3 * d
    if d not in (768, 1024) or proj.shape != (m // 512, 512, n) or m % 512:
        raise ValueError("Expected aligned H128 decoder projection")
    direct._check_buffers(
        proj.device,
        [x, w, u],
        [
            ((m, d), torch.bfloat16),
            ((n, d), torch.bfloat16),
            ((m * n // 8,), torch.float32),
        ],
    )
    if x.data_ptr() % 32 or w.data_ptr() % 32 or u.data_ptr() % 16:
        raise ValueError("Expected aligned inputs and random draws")
    qx, tx, qw, tw, peaks, part = rotary.transform(
        proj, norm, cos, sin, q, k, v, rows=8, tiles=tiles, zero_safe=tiles > 1
    )
    ax = tx.new_empty(tx.shape, dtype=torch.float8_e4m3fn)
    aw = tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn)
    fx, fw = u.new_empty(2), u.new_empty(2)
    extra = [*direct._alloc(x, d, m), *direct._alloc(w, d, n)]
    rounding = RoundBoth(
        *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    )
    launch(
        RoundAxes(rounding),
        m,
        d,
        x,
        w,
        *extra,
        tx,
        tw,
        *peaks.split(1),
        *u.chunk(2),
        ax,
        aw,
        fx,
        fw,
    )
    return [qx, ax, qw, aw, fx, fw, *extra, part]


@axes.register_fake
def fake_axes(proj, norm, cos, sin, q, k, v, u, x, w, tiles=1):
    return [
        *direct._axes_fake(proj.flatten(0, 1), u, [x, w]),
        cos.new_empty((proj.numel() // (192 * 8), 2, 64)),
    ]


class DirectPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, norm, cos, sin, plan):
        ctx.plan = plan[:4]
        ctx.tiles = plan[4] if len(plan) == 5 else 1
        if len(plan) not in (4, 5) or ctx.tiles not in (1, 2, 4):
            raise ValueError("Expected a paired projection plan with 1, 2 or 4 tiles")
        if isinstance(plan[0], tuple):
            from .situ_rotary_panels import panels

            rows, tile, *options = plan[0]
            proj, qk = panels(x, w, norm, cos, sin, rows, tile, "stream", *options)
        else:
            proj = direct._direct_forward(x, w, plan[0]).view(-1, 512, w.shape[0])
            qk = rotary.rope.forward(proj, norm, cos, sin)
        ctx.save_for_backward(proj, norm, cos, sin, x, w)
        q, k = qk.unbind(0)
        return q, k, proj.view(proj.shape[0], 512, 3, -1, 64)[:, :, 2]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, q, k, v):
        proj, norm, cos, sin, x, w = ctx.saved_tensors
        draws = torch.rand(
            proj.numel() // 8 + 256, device=x.device, dtype=torch.float32
        )
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa, part = axes(
            proj,
            norm,
            cos,
            sin,
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            draws[256:],
            x,
            w,
            ctx.tiles,
        )
        _, dx, dw, order = ctx.plan
        if order not in ("dx_first", "dw_first"):
            raise ValueError("Expected paired projection schedule")
        grad, weight = direct._direct_products(
            [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw], dx, dw, order == "dx_first"
        )
        return grad, weight, part.sum(0).to(norm.dtype), None, None, None
