"""Experimental D768 solver preserving independent BF16 norm reductions."""

from functools import partial
from unittest.mock import patch

import torch

from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon import FullMomentum, FullPublish
from rtx.kernels.mxfp8_saved import launch

from . import situ_dense_muon as dense


def symmetric(x, poly, k, stages, warps):
    n, r, w = x.shape
    tall = not x.is_contiguous()
    source = x.mT if tall else x
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not source.is_contiguous()
        or x.data_ptr() % 16
        or not 0 < n <= 65535
        or max(x.numel(), n * r * r) >= 2**31
    ):
        raise ValueError(
            "Expected aligned contiguous BF16 CUDA matrices or their transposes"
        )
    op = SymGram(
        rows=r,
        width=w,
        bf16=True,
        tall=tall,
        poly=poly,
        k_step=k,
        stages=stages,
        warps=warps,
        single_barrier=stages >= 3,
    )
    dst = x.new_empty(n, r, r)
    launch(op, n, 1, source.view(torch.int32), dst.view(torch.int32))
    return dst


def direction(rows, parts, clip):
    base = parts[0][0]
    x = base.new_empty((len(parts), *base.shape))
    for (p, _, buf), dst in zip(parts, x.unbind(), strict=True):
        if not p.grad.is_contiguous() or p.grad.data_ptr() % 8:
            raise ValueError("Expected aligned dense gradients")
        launch(FullMomentum(), p.numel(), 1, buf, p.grad, clip, dst)
    x = x.view(-1, rows, base.shape[1])
    if rows > base.shape[1]:
        x = x.mT
    norm = torch.cat(
        [
            torch.linalg.vector_norm(part, dim=(-1, -2), keepdim=True)
            for part in x.split(base.shape[0] // rows)
        ]
    )
    return x / norm.clamp_min(1e-7)


def iterate(x):
    for _ in range(5):
        g = symmetric(x, False, 64, 3, 4)
        z = symmetric(g, True, 64, 3, 4)
        x = torch.baddbmm(x, z, x, beta=3.4445)
    return x


def publish(rows, parts, delta, rates):
    base = parts[0][0]
    if rows > base.shape[1]:
        delta = delta.mT
    values = delta.contiguous().view(len(parts), *base.shape)
    for (p, m, _), step in zip(parts, values.unbind(), strict=True):
        launch(FullPublish(False), p.numel(), 1, m, step, p, p.new_empty(0), rates)


def grouped(plan, clip, rates, *, join=False):
    shapes = [(rows, *parts[0][0].shape, len(parts)) for rows, parts in plan]
    depth = shapes[0][-1] if shapes else 0
    if depth not in (4, 8) or sorted(shapes) != [
        (64, 2304, 768, depth),
        (512, 1024, 768, depth),
        (768, 768, 512, depth),
        (768, 768, 768, depth),
    ]:
        raise ValueError("Expected the four groups of the E128 D768 benchmark")
    shared = []
    for rows, parts in plan:
        x = direction(rows, parts, clip)
        if join and x.shape[1] == 512:
            shared.append((rows, parts, x))
        else:
            publish(rows, parts, iterate(x), rates)
    if join:
        z = iterate(torch.cat([x for _, _, x in shared]))
        for (rows, parts, _), delta in zip(
            shared, z.split([len(x) for _, _, x in shared]), strict=True
        ):
            publish(rows, parts, delta, rates)


def install(join=False):
    return patch.object(dense, "grouped", partial(grouped, join=join))
