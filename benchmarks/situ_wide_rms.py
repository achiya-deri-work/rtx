"""D768 routed-only normalization for the E128 matched training recipe."""

import cutlass
import torch
from cutlass import Float32, cute

from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon import FullMomentum, NormalizeBF16
from rtx.kernels.expert_muon_apply import BF16Apply
from rtx.kernels.expert_muon_wide_rms import WidePublish, WideRMS
from rtx.kernels.mxfp8_saved import launch

from . import situ_h128_muon
from .situ_directional import Directional


class Pending(Directional):
    @cute.jit
    def fit(self, words, outer, distance: cutlass.Constexpr):
        return Directional.fit(self, words, outer * Float32(1 / 768), distance)


def direction(x, down):
    n = len(x)
    denom = torch.linalg.vector_norm(
        x.mT if down else x, dim=(-1, -2), keepdim=True
    ).clamp_min_(1e-7)
    src = x.view(torch.int32)
    dst = torch.empty_like(src)
    launch(NormalizeBF16(98304), n, 1, src, denom)
    gram = SymGram(
        rows=128,
        width=768,
        bf16=True,
        tall=down,
        stages=3,
        k_step=32,
        single_barrier=True,
    )
    poly = SymGram(rows=128, width=128, bf16=True, poly=True, stages=2)
    apply = BF16Apply(down=down, hidden=128, width=768, stages=3, single_barrier=True)
    g = x.new_empty((n, 128, 64), dtype=torch.int32)
    z = torch.empty_like(g)
    for _ in range(5):
        launch(gram, n, 1, src, g)
        launch(poly, n, 1, g, z)
        a, b = (src, z) if down else (z, src)
        launch(apply, n, 1, a, b, dst)
        src, dst = dst, src
    return src.view(torch.bfloat16)


@torch.no_grad()
def solve(x, master, model, peaks, rates, *, schedule):
    down = x.shape[-1] == 128
    logical = (128, 768, 128) if down else (256, 128, 768)
    shape = logical if down else (128, 256, 768)
    if x.shape != logical or schedule != situ_h128_muon.Schedule(gram_k=32):
        raise ValueError("Expected E128 H128 D768 and the fixed Muon schedule")
    args = [
        (x, logical, torch.bfloat16),
        (model, shape, torch.bfloat16),
        (master, shape, torch.float32),
        (rates, (2,), torch.float32),
    ]
    if peaks is not None:
        args.append((peaks, (x.numel() // 1024 + 1,), torch.float32))
    for t, s, dtype in args:
        if (
            t.shape != s
            or t.dtype != dtype
            or not t.is_cuda
            or t.device != x.device
            or not t.is_contiguous()
            or t.data_ptr() % 8
        ):
            raise ValueError("Invalid optimizer buffers")
    if x.untyped_storage().data_ptr() == master.untyped_storage().data_ptr():
        raise ValueError("Master and direction storage must differ")
    # After five applications the direction lives in the alternate workspace.
    # The input lookahead buffer is dead and may be reused for the staged model.
    delta = direction(x, down)
    scales = master.new_empty(len(x))
    launch(WideRMS(), len(x), 1, delta, scales)
    launch(
        WidePublish(peaks is not None),
        len(x),
        1,
        master,
        delta,
        scales,
        rates,
        model,
        peaks if peaks is not None else master.new_empty(0),
    )


@torch.no_grad()
def packed(w, g, rates, clip):
    look = torch.empty_like(g)
    launch(FullMomentum(), g.numel(), 1, w.m, g, clip, look)
    x = look.view(-1, 128, 768) if w.pack.gate else look
    solve(
        x, w.master, look, w.peaks, rates, schedule=situ_h128_muon.Schedule(gram_k=32)
    )
    encoder = Pending(w.pack.rows, w.pack.width, w.pack.gate, True, w.pack.panel)
    launch(encoder, g.numel() // g.shape[-1], g.shape[-1], look, w.next, *w.layouts)
