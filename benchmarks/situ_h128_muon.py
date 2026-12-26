"""Exact five-step BF16 expert Muon on physical H128 weight banks."""

from dataclasses import dataclass, replace

import torch

from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon import FullPublish, NormalizeBF16
from rtx.kernels.expert_muon_apply import BF16Apply
from rtx.kernels.mxfp8_saved import launch


@dataclass(frozen=True)
class Schedule:
    gram_k: int = 64
    gram_stages: int = 3
    gram_warps: int = 4
    poly_stages: int = 2
    columns: int = 2
    apply_stages: int = 3
    publish: int = 8


@torch.no_grad()
def solve(x, master, model, peaks, rates, *, schedule, chunk=0):
    """Consume a BF16 Nesterov direction and update the corresponding bank.

    Gate and up are already separated by a view. Down stays tall throughout.
    The initial norm uses Torch's original orientation and reduction tree.
    """
    if x.ndim != 3 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("Expected CUDA BF16 physical matrices")
    batch, r, c = x.shape
    width = max(r, c)
    down = r > c
    if min(r, c) != 128 or width not in (512, 768, 1024) or not 0 < x.numel() < 2**31:
        raise ValueError("Expected H128 and D512, D768 or D1024")
    n = x.numel()
    tensors = [
        (x, x.dtype, n),
        (model, x.dtype, n),
        (master, torch.float32, n),
        (rates, torch.float32, 2),
    ]
    if peaks is not None:
        tensors.append((peaks, x.dtype, n // 128))
    if any(
        t.dtype != dtype
        or t.device != x.device
        or t.numel() != size
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t, dtype, size in tensors
    ):
        raise ValueError("Invalid H128 solver buffers")
    shape = (batch, r, c) if down else (batch // 2, 256, c)
    if model.shape != shape or master.shape != shape:
        raise ValueError("Wrong physical expert layout")
    if len({t.untyped_storage().data_ptr() for t, _, _ in tensors}) != len(tensors):
        raise ValueError("Use distinct storage for solver inputs and outputs")
    gram = SymGram(
        rows=128,
        width=width,
        bf16=True,
        tall=down,
        stages=schedule.gram_stages,
        warps=schedule.gram_warps,
        k_step=schedule.gram_k,
        single_barrier=schedule.gram_stages >= 3,
    )
    poly = SymGram(
        rows=128,
        width=128,
        bf16=True,
        poly=True,
        stages=schedule.poly_stages,
        single_barrier=schedule.poly_stages >= 3,
    )
    apply = BF16Apply(
        down=down,
        hidden=128,
        width=width,
        columns=schedule.columns,
        stages=schedule.apply_stages,
        single_barrier=True,
    )
    collect = peaks is not None
    final = replace(
        apply, columns=2, publish_unroll=schedule.publish, collect_peaks=collect
    )
    denom = torch.linalg.vector_norm(
        x.mT if down else x, dim=(-1, -2), keepdim=True
    ).clamp_min_(1e-7)
    if type(chunk) is not int or chunk < 0 or chunk % 8:
        raise ValueError("Expected a nonnegative multiple of eight matrices")
    # The norm reduction keeps its original leading extent. Only independent
    # iterations are partitioned, including the final master and peak stores.
    size = chunk or batch
    for start in range(0, batch, size):
        part = slice(start, start + size)
        tiles = x[part]
        _iterate(
            tiles,
            master.view_as(x)[part],
            model.view_as(x)[part],
            peaks.view(batch, width)[part] if collect else None,
            rates,
            denom[part],
            gram,
            poly,
            apply,
            final,
            schedule.publish,
        )


def _iterate(x, master, model, peaks, rates, denom, gram, poly, apply, final, publish):
    batch, r, c = x.shape
    width = max(r, c)
    down = r > c
    collect = peaks is not None
    n = x.numel()
    launch(NormalizeBF16(width * 128), batch, 1, x.view(torch.int32), denom)
    g = x.new_empty((batch, 128, 64), dtype=torch.int32)
    z = torch.empty_like(g)
    peak = peaks if collect else x.new_empty(0)
    src = x.view(torch.int32)
    dst = torch.empty_like(src)
    for i in range(5):
        launch(gram, batch, 1, src, g)
        launch(poly, batch, 1, g, z)
        a, b = (src, z) if down else (z, src)
        if i == 4 and publish:
            launch(final, batch, 1, a, b, master, model, peak, rates)
            return
        launch(apply, batch, 1, a, b, dst)
        src, dst = dst, src
    launch(
        FullPublish(collect), n, 1, master, src.view(torch.bfloat16), model, peak, rates
    )
