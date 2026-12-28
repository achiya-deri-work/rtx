"""Repeated fixed groups or one ragged MHA batch sharing final output and projection-gradient storage.

Each group owns complete sequences. Forward preserves the existing
per-group execution and joins O. Backward writes dV into its final third, then the inverse kernel
writes dQ and replaces dK in place. The pre-norm projection still owns both
NVFP4 gradient fits and rounding, including one pair of global peaks.
"""

import torch
from torch import Tensor
from torch.library import custom_op

from . import _mxfp8_cute as mx


def _geometry(x, cu, bound, plan, packed=False):
    if x.ndim != 3 or cu.ndim != 1 or bound <= 0 or cu.numel() <= 1:
        raise ValueError("Expected token-major gradients and one full group of offsets")
    capacity = (cu.numel() - 1) * bound
    if packed and x.size(0) > capacity:
        raise ValueError("Packed batch exceeds slot capacity")
    # For ragged inputs the bound is a maximum, never a sequence stride.
    size = x.size(0) if packed else capacity
    p = mx._check(plan)
    if not all(p) or mx.BWD[p.backward].group != 1 or not x.size(0) or x.size(0) % size:
        raise ValueError("Expected complete MHA groups with native CuTe schedules")
    return size


def _forward(x, cu, tables, bound, eps, plan, packed=False):
    n = _geometry(x, cu, bound, plan, packed)
    if x.size(1) % 3 or len(tables) != 4:
        raise ValueError("Expected QKV with compact RoPE tables")
    parts = [
        mx._forward(*chunk.chunk(3, 1), cu, bound, 0, False, tables, eps, plan) for chunk in x.split(n)
    ]
    output = torch.cat([v[0] for v in parts], dim=0) if len(parts) > 1 else parts[0][0]
    return [output, *(z for v in parts for z in v[1:])]


@custom_op("rtx::cute_batch_qkv_backward", mutates_args=(), device_types="cuda")
def _backward(
    dy: Tensor, cu: Tensor, saved: list[Tensor], tables: list[Tensor], bound: int, plan: list[int],
    packed: bool = False,
) -> list[Tensor]:
    n = _geometry(dy, cu, bound, plan, packed)
    if len(tables) != 4 or len(saved) != 1 + 10 * (len(dy) // n) or saved[0].shape != dy.shape:
        raise ValueError("Expected one saved output and ten tensors per group")
    dx = dy.new_empty((dy.size(0), 3 * dy.size(1), dy.size(2)))
    w, g = tables[:2]
    grads = [dx]
    for i, (dyi, dst, oi) in enumerate(zip(dy.split(n), dx.split(n), saved[0].split(n), strict=True)):
        state = [oi, *saved[1 + 10 * i : 11 + 10 * i]]
        p = mx._check_backward(dyi, cu, state, tables, bound, 0, plan)
        if state[3].shape != state[5].shape:
            raise ValueError("Expected MHA with equal Q, K and V head counts")
        dq, dk, _ = mx._grad(dyi, cu, state, bound, 0, False, p, combined=True, destination=dst)
        _, _, partial = mx._inverse(dq, dk, tables, state, p.inverse, combined=True, projected=True)
        dw, dg = torch.empty_like(w), torch.empty_like(g)
        mx.launch(mx.Finish(dy.size(1), dy.size(2), hq=dy.size(1)), n, 1, 1, partial.sum(0), w, g, dw, dg)
        grads.extend((dw, dg))
    return grads


@_backward.register_fake
def _fake_backward(dy, cu, saved, tables, bound, plan, packed=False):
    n = _geometry(dy, cu, bound, plan, packed)
    return [
        dy.new_empty((dy.size(0), 3 * dy.size(1), dy.size(2))),
        *(torch.empty_like(x) for _ in range(len(dy) // n) for x in tables[:2]),
    ]


class _Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, g, sin, cos, cu, bound, eps, plan, packed):
        state = _forward(x, cu, [w, g, sin, cos], bound, eps, list(plan), packed)
        ctx.save_for_backward(cu, w, g, sin, cos, *state)
        ctx.opts = bound, list(plan), packed
        return state[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        cu, w, g, sin, cos, *state = ctx.saved_tensors
        dx, dw, dg, *tail = _backward(dy, cu, state, [w, g, sin, cos], *ctx.opts)
        for a, b in zip(tail[::2], tail[1::2], strict=True):
            dw, dg = dw + a, dg + b
        return dx, dw, dg, None, None, None, None, None, None, None


@torch.compiler.allow_in_graph
def grouped_qkv(x, w, g, sin, cos, cu, bound, eps, plan):
    """Internal fixed-length path. cu, sin and cos describe one repeated group."""
    return _Grouped.apply(x, w, g, sin, cos, cu, bound, eps, plan, False)


@torch.compiler.allow_in_graph
def packed_qkv(x, w, g, sin, cos, cu, bound, eps, plan):
    """Single noncausal MHA pool with one joined gradient for the QKV producer."""
    return _Grouped.apply(x, w, g, sin, cos, cu, bound, eps, plan, True)
