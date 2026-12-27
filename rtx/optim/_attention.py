"""Experimental bidirectional, fixed-length BF16 attention with packed QKV."""

import torch
from torch import Tensor

from ._linear import _Join, direct_pair


@torch.library.custom_op("rtx_optim::rotary_panels", mutates_args=(), device_types="cuda")
def _panels(
    a: Tensor,
    b: Tensor,
    sa: Tensor,
    sb: Tensor,
    f: Tensor,
    w: Tensor,
    c: Tensor,
    s: Tensor,
    eps: float,
    tile: str,
    rows: int,
) -> list[Tensor]:
    from ..experimental_direct_projection import _prepared
    from ..kernels.mxfp8_saved import launch
    from ..kernels.optim_rotary import Rotate

    m, n = len(a), len(b)
    if rows <= 0 or rows % 128 or m % rows:
        raise ValueError("Expected complete aligned panels")
    y, q, k = _panels_fake(a, b, sa, sb, f, w, c, s, eps, tile, rows)
    with torch.cuda.device(a.device):
        for offset in range(0, m, rows):
            r = slice(offset, offset + rows)
            _prepared(a[r], b, sa[r], sb, f, tile, y[r])()
            launch(Rotate(n // 192, eps), rows, n, y[r], w, c[r], s[r], q[r], k[r])
    return [y, q, k]


@_panels.register_fake
def _panels_fake(a, b, sa, sb, f, w, c, s, eps, tile, rows):
    return [a.new_empty((len(a), n), dtype=torch.bfloat16) for n in (len(b), len(b) // 3, len(b) // 3)]


@torch.library.custom_op("rtx_optim::rotary_axes", mutates_args=(), device_types="cuda")
def _axes(
    x: Tensor,
    w: Tensor,
    c: Tensor,
    s: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    u: Tensor,
    eps: float,
    tiles: int,
) -> list[Tensor]:
    from .. import experimental_direct_projection as direct
    from ..kernels.eden_direct import RoundBoth
    from ..kernels.mxfp8_saved import launch
    from ..kernels.optim_rotary import Pack
    from ..kernels.situ_eden import prepare

    m, n = x.shape
    h = n // 192
    if tiles not in (1, 2, 4) or m % (128 * tiles):
        raise ValueError("Incomplete inverse rotation tile")
    with torch.cuda.device(x.device):
        qx, tx, qw, tw, maxima = direct._dual_peaks_fake(x, u, u)
        _, ax, _, aw, fx, fw, part = _axes_fake(x, w, c, s, q, k, v, u, eps, tiles)
        peaks = u.new_empty(m * h // 16)
        launch(
            Pack(True, False, heads=h, rows=8, tiles=tiles, zero_safe=True, vector=True, eps=eps),
            m,
            n,
            x,
            w,
            c,
            s,
            q,
            k,
            v,
            qx,
            tx,
            qw,
            tw,
            part,
            peaks,
            maxima,
        )
        rounding = RoundBoth(*(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw)))
        launch(rounding, m, n, tx, tw, *maxima.split(1), *u.chunk(2), ax, aw, fx, fw)
    return [qx, ax, qw, aw, fx, fw, part]


@_axes.register_fake
def _axes_fake(x, w, c, s, q, k, v, u, eps, tiles):
    from ..experimental_direct_projection import _axes_fake as allocate

    return [*allocate(x, u, []), w.new_empty((len(x) // 8, x.size(1) // 192, 2, 64))]


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, edge, w, c, s, eps, q, sc, tq, ts, opt, gain, norm_eps, tuning):
        from ._prenorm import _pack

        if gain is None:
            a, sa, at, st, f = direct_pair(x, False)
            inv = None
        else:
            a, sa, at, st, f, inv = _pack(x, gain, norm_eps, True, True, *tuning)
        tile, rows = opt[0] if isinstance(opt[0], tuple) else (opt[0], len(x))
        y, query, key = _panels(a, q, sa, sc, f, w, c, s, eps, tile, rows)
        ctx.save_for_backward(y, w, c, s, at, st, tq, ts, x if gain is not None else None, gain, inv)
        ctx.opt, ctx.eps = opt, eps
        return query, key, y.chunk(3, 1)[2]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, q, k, v):
        from ..experimental_direct_projection import _direct_products, _gemm
        from ._prenorm import _norm_vjp

        y, w, c, s, xt, st, tq, ts, x, gain, inv = ctx.saved_tensors
        opt = ctx.opt
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        qx, ax, qw, aw, fx, fw, part = _axes(
            y, w, c, s, q.contiguous(), k.contiguous(), v.contiguous(), draws[256:], ctx.eps, opt[4]
        )
        lhs, rhs = [qx, tq, ax, ts, fx], [qw, xt, aw, st, fw]
        if opt[3] == "serial":
            dx, dw = _gemm(*lhs, opt[1]), _gemm(*rhs, opt[2])
        else:
            dx, dw = _direct_products(lhs, rhs, opt[1], opt[2], opt[3] == "dx_first")
        dg = None
        if gain is not None:
            dx, dg = _norm_vjp(x, gain, inv, dx, True, True)
        return (dx, dw, part.sum(0).transpose(0, 1).contiguous()) + (None,) * 8 + (dg, None, None)


def _effective(layer):
    h = layer.log_gain.numel()
    return torch.stack(
        (
            layer.qk_weight[0].float() * layer.log_gain.float().view(h, 1).exp(),
            layer.qk_weight[1].float().expand(h, -1),
        )
    )


def _project(layer, x, c, s, pre=None):
    from ._prenorm import _tuning_args

    stack = layer.q_proj.product.stack
    m, d = x.shape
    if (
        stack.kind != "direct"
        or d not in (512, 768, 1024)
        or tuple(stack.widths) != (d, d, d)
        or layer.head_dim != 64
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or m % 128
        or not 0 < m <= 65536
        or any(
            t.shape != (m, 32)
            or t.dtype != torch.float32
            or not t.is_contiguous()
            or t.device != x.device
            or t.requires_grad
            for t in (c, s)
        )
    ):
        raise ValueError(
            "Expected aligned NVFP4 self attention with 64-wide heads and FP32 split-half tables"
        )
    edge = _Join.apply(*stack.edges)
    w = _effective(layer)
    g, eps, tuning = None, 0.0, ()
    if pre is not None:
        g, eps, tuning = pre.weight, pre.eps, _tuning_args(stack, None)
        if (
            g.dtype != torch.float32
            or g.shape != (d,)
            or not g.is_contiguous()
            or eps is None
            or eps <= 0
        ):
            raise ValueError("Expected FP32 gain and positive RMSNorm epsilon")
    unit = stack.rotary
    seed = (*stack.tiles, 1)
    option = seed
    if torch.compiler.is_compiling() or unit.search.mode == "off" or not torch.is_grad_enabled():
        option = unit.search.by_shape.get((m, x.requires_grad, 3 * d, d), seed)
    else:
        leaf = edge.detach().requires_grad_()

        def run(value, option, route):
            return _Rotary.apply(
                value, leaf, w.detach(), c, s, layer.eps, *stack.data, option, g, eps, tuning
            )

        option = unit.search.select(unit, x, seed, run, joined=leaf)
    return _Rotary.apply(x, edge, w, c, s, layer.eps, *stack.data, option, g, eps, tuning)


def fixed_attention(layer, x, sin, cos, length, *, pre=None, fused=True):
    """Benchmark adapter for fixed-length bidirectional training only."""
    from ._prenorm import rmsnorm_linear

    stack = layer.q_proj.product.stack
    if fused:
        values = _project(layer, x, cos, sin, pre)
    else:
        y = stack.project(x, 0, 3) if pre is None else rmsnorm_linear(x, stack, pre.weight, pre.eps)
        q, k, v = y.chunk(3, -1)
        a = torch.stack((q, k)).view(2, len(x), -1, 64).float()
        a = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + layer.eps) * _effective(layer)[:, None]
        l, r = a.chunk(2, -1)
        c, s = cos[:, None], sin[:, None]
        q, k = torch.cat((l * c - r * s, r * c + l * s), -1).bfloat16().unbind()
        values = q, k, v
    q, k, v = (a.reshape(-1, length, x.size(1) // 64, 64).transpose(1, 2) for a in values)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return layer.out_proj(out.transpose(1, 2).reshape_as(x))
