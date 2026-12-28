"""Backward bridge from packed MXFP8 attention to a direct NVFP4 QKV projection."""

import torch
from torch import Tensor

from .. import _mxfp8_cute as mx
from .._mxfp8_cute_batch import _geometry


def _encode(dq, dk, dv, tables, state, draws, tiles=2, unroll=4):
    from ..experimental_situ_eden import _alloc
    from ..kernels.eden_direct import RoundBoth
    from ..kernels.mx_inverse_axes import InverseAxes
    from ..kernels.mxfp8_saved import launch
    from ..kernels.situ_eden import prepare

    m, heads, d = dq.shape
    if tiles not in (1, 2, 4) or m % (64 * tiles):
        raise ValueError("Inverse packing requires complete CTA tiles")
    n = heads * d * 3
    w, gain, sin, cos = tables
    qx, tx = _alloc(dq, m, n, True)
    qw, tw = _alloc(dq, n, m, True)
    part = w.new_empty((m // 16, 2 * heads, d))
    partial = w.new_empty(2 * (m * heads // 32 + m * heads // 64))
    peaks = w.new_empty(2)
    launch(
        InverseAxes(heads=heads, tiles=tiles, unroll=unroll),
        m,
        n,
        dq,
        w,
        cos,
        sin,
        gain,
        dk,
        dv,
        qx,
        tx,
        qw,
        tw,
        part,
        partial,
        peaks,
        *state[3:7],
        *state[-2:],
    )
    ax, aw = (t.new_empty(t.shape, dtype=torch.float8_e4m3fn) for t in (tx, tw))
    fx, fw = w.new_empty(2), w.new_empty(2)
    rounding = RoundBoth(
        *(prepare("partner_z", *t.shape, pack_scales=True) for t in (tx, tw))
    )
    launch(rounding, m, n, tx, tw, *peaks.split(1), *draws.chunk(2), ax, aw, fx, fw)
    dw, dg = torch.empty_like(w), torch.empty_like(gain)
    mx.launch(mx.Finish(heads, d, hq=heads), m, 1, 1, part.sum(0), w, gain, dw, dg)
    return [qx, ax, qw, aw, fx, fw, dw, dg]


@torch.library.custom_op(
    "rtx_optim::packed_qkv_axes", mutates_args=(), device_types="cuda"
)
def _axes(
    dy: Tensor,
    cu: Tensor,
    state: list[Tensor],
    tables: list[Tensor],
    bound: int,
    plan: list[int],
    draws: Tensor,
) -> list[Tensor]:
    from ..experimental_situ_eden import _aligned, _check_buffers

    m = _geometry(dy, cu, bound, plan, True)
    if len(tables) != 4 or dy.shape[1:] != (16, 64):
        raise ValueError("Expected compact RoPE tables and 16 MHA heads of width 64")
    p = mx._check_backward(dy, cu, state, tables, bound, 0, plan)
    if state[3].shape != state[5].shape or mx.ROWS[p.inverse].rows != 16:
        raise ValueError("Expected equal QKV shapes and 16-row inverse reductions")
    _aligned(m, 3072)
    _check_buffers(dy.device, [draws], [((m * 3072 // 8,), torch.float32)])
    with torch.cuda.device(dy.device):
        dq, dk, dv = mx._grad(dy, cu, state, bound, 0, False, p)
        return _encode(
            dq,
            dk,
            dv,
            tables,
            state,
            draws if draws.data_ptr() % 16 == 0 else draws.clone(),
        )


@_axes.register_fake
def _fake_axes(dy, cu, state, tables, bound, plan, draws):
    from ..experimental_situ_eden import _alloc

    m, n = dy.size(0), dy.size(1) * dy.size(2) * 3
    return [
        *_alloc(dy, m, n),
        *_alloc(dy, n, m),
        draws.new_empty(2),
        draws.new_empty(2),
        torch.empty_like(tables[0]),
        torch.empty_like(tables[1]),
    ]


class _Packed(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        w,
        edge,
        q,
        s,
        tq,
        ts,
        eps,
        tiles,
        tuning,
        weight,
        gain,
        sin,
        cos,
        cu,
        bound,
        qeps,
        plan,
    ):
        from .._mxfp8_cute_batch import _forward
        from ..experimental_direct_projection import _gemm
        from ._linear import _panels
        from ._prenorm import _pack

        a, sc, at, st, factors, inv = _pack(x, w, eps, True, True, *tuning)
        if isinstance(tiles[0], tuple):
            y = _panels(a, q, sc, s, factors, *tiles[0])
        else:
            y = _gemm(a, q, sc, s, factors, tiles[0])
        state = _forward(
            y.view(len(x), 48, 64),
            cu,
            [weight, gain, sin, cos],
            bound,
            qeps,
            list(plan),
            True,
        )
        ctx.save_for_backward(
            x, w, inv, at, st, tq, ts, weight, gain, sin, cos, cu, *state
        )
        ctx.opts = tiles, bound, list(plan)
        return state[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from ._prenorm import _norm_vjp, _nv_products

        x, w, inv, at, st, tq, ts, weight, gain, sin, cos, cu, *state = (
            ctx.saved_tensors
        )
        tiles, bound, plan = ctx.opts
        # Keep the same reserved prefix and one pair of global maxima as _nv_vjp.
        draws = torch.rand(
            dy.numel() * 3 // 8 + 256, device=dy.device, dtype=torch.float32
        )
        *axes, dw, dg = _axes(
            dy.contiguous(),
            cu,
            state,
            [weight, gain, sin, cos],
            bound,
            plan,
            draws[256:],
        )
        dz, de = _nv_products(axes, at, st, tq, ts, tiles, True, True)
        dx, dw_norm = _norm_vjp(x, w, inv, dz, True, True)
        return (dx, dw_norm, de) + (None,) * 7 + (dw, dg) + (None,) * 6


@torch.compiler.allow_in_graph
def apply(*args):
    return _Packed.apply(*args)
