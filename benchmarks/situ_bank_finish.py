"""Experimental H128 expert publication across the E128 model blocks."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, cute

from rtx.kernels.expert_muon import FullMomentum
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import _block_max

from . import situ_dense_muon as dense
from . import situ_packed_state as state
from .situ_adam_finish import ReadPending
from .situ_h128_muon import _iterate


@dataclass(frozen=True)
class Publication:
    """Each block occupies [2N summaries, previous, pad3, N summaries, previous, pad3]."""

    down: int
    chunk: int = 0

    def __post_init__(self):
        if (
            self.down < 4
            or self.down % 4
            or self.chunk < 0
            or self.chunk
            and (self.chunk % 4 or self.down % (4 * self.chunk))
        ):
            raise ValueError("Expected full aligned scale reductions")

    @cute.jit
    def __call__(self, x, args, banks: Int32, width: Int32, stream):
        scratch, outer, flags = args
        if cutlass.const_expr(self.chunk != 0):
            self.reduce(x, scratch).launch(
                grid=(banks // 2 * (3 * self.down // self.chunk), 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )
        self.finish(x, scratch, outer, flags).launch(
            grid=(banks, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def reduce(self, x, scratch):
        block = cute.arch.block_idx()[0]
        # Skip the two history words and their padding without reading them.
        flat = block * self.chunk
        offset = (
            flat
            + 8 * (flat // (3 * self.down))
            + 4 * ((flat % (3 * self.down)) // (2 * self.down))
        )
        top = _block_max(x, offset, offset + self.chunk)
        if cute.arch.thread_idx()[0] == 0:
            scratch[block] = top.bitcast(Float32)

    @cute.kernel
    def finish(self, x, scratch, outer, flags):
        bank = cute.arch.block_idx()[0]
        flat = (bank // 2) * 3 * self.down + (bank % 2) * 2 * self.down
        n = (2 - bank % 2) * self.down
        lo = flat + bank * 4
        if cutlass.const_expr(self.chunk != 0):
            top = _block_max(scratch, flat // self.chunk, (flat + n) // self.chunk)
        else:
            top = _block_max(x, lo, lo + n)
        if cute.arch.thread_idx()[0] == 0:
            factor = x[lo + n] * Float32(1 / 768)
            value = top.bitcast(Float32)
            outer[4 * bank] = factor
            x[lo + n] = cute.arch.fmax(value, Float32(1e-20), nan=True)
            if not (value <= factor * Float32(1792)):
                flags[4 * bank] = Int32(1)


class Banks:
    def __init__(self, writers, chunk):
        first = writers[0]
        n = writers[1].peaks.numel() - 1
        self.kernel = Publication(n, chunk)
        count = len(writers)
        if count % 2 or any(
            w.peaks.numel() != n * (2 - i % 2) + 1
            or w.master.device != first.master.device
            for i, w in enumerate(writers)
        ):
            raise ValueError("Expected alternating gate/up and down banks")
        self.peaks = first.master.new_empty((count // 2) * (3 * n + 8))
        self.scratch = first.master.new_empty(
            count // 2 * (3 * n // chunk) if chunk else 1
        )
        self.outer = first.master.new_empty((count, 4))
        self.flags = self.outer.new_zeros(self.outer.shape, dtype=torch.int32)
        start = 0
        for i, w in enumerate(writers):
            end = start + w.peaks.numel()
            w.peaks = self.peaks[start:end]
            w.peaks[-1:].copy_(w.next)
            w.next = w.peaks[-1:]
            w.outer = self.outer[i, :1].copy_(w.outer)
            w.violation = self.flags[i, :1]
            start = end + 3
        assert start == self.peaks.numel()

    def publish(self):
        launch(
            self.kernel,
            len(self.flags),
            1,
            self.peaks,
            self.scratch,
            self.outer,
            self.flags,
        )


def muon_bank(w, g, rates, clip):
    look = torch.empty_like(g)
    launch(FullMomentum(), g.numel(), 1, w.m, g, clip, look)
    x = look.view(-1, 128, g.shape[-1]) if w.pack.gate else look
    denom = torch.linalg.vector_norm(
        x if w.pack.gate else x.mT, dim=(-1, -2), keepdim=True
    ).clamp_min_(1e-7)
    _iterate(
        x,
        w.master,
        w.payload,
        w.peaks,
        rates,
        denom,
        w.gram,
        w.poly,
        w.apply,
        w.final,
        8,
    )


class Update(state.Update):
    """Reuse clip and AdamW scalars. All writers finish before the next replay."""

    def __init__(self, model, opt, *args, chunk=None, **kwargs):
        super().__init__(model, opt, *args, **kwargs)
        if (
            len(model.layers) not in (4, 8)
            or len(self.writers) != 2 * len(model.layers)
            or self.banks
            or self.muon
            and self.dense_plan is None
        ):
            raise ValueError("Expected a four- or eight-block grouped E128 trainer")
        writers = [w for _, w in self.writers]
        if not self.muon:
            for w in writers:
                # The compact AdamW kernel reads the previous peak, unlike the
                # original adapter which launched a separate multiply per bank.
                w.writer = ReadPending(
                    w.pack.rows, w.pack.width, w.pack.gate, True, w.pack.panel, True
                )
                w.peaks = w.master.new_empty(w.master.numel() // 256 + 1)
        self.publication = Banks(
            writers, (1024 if self.muon else 2048) if chunk is None else chunk
        )
        self.flags = self.publication.flags
        for i, layer in enumerate(model.layers):
            a, b = writers[2 * i : 2 * i + 2]
            layer.mlp.published_weights = (a.outer, b.outer, *a.layouts, *b.layouts)

    @torch.no_grad()
    def __call__(self):
        self.step.add_(1)
        norms = torch._foreach_norm(
            [p.grad for p in self.params], 2, dtype=torch.float32
        )
        norm = torch.linalg.vector_norm(torch.stack(norms))
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        for p, m in self.ordinary:
            m.grad = p.grad.float() * clip
        self.adam.step()
        for p, m in self.ordinary:
            p.copy_(m)
        if self.muon:
            dense.grouped(self.dense_plan, clip, self.rates)
        else:
            scalars = torch.stack(
                (
                    clip,
                    self.lr * 0.1,
                    self.lr / (1 - 0.9**self.step),
                    (1 - 0.95**self.step).sqrt(),
                )
            )
        for p, w in self.writers:
            g = p.grad
            if (
                g.dtype != torch.bfloat16
                or not g.is_contiguous()
                or g.data_ptr() % 8
                or g.shape != w.master.shape
            ):
                raise ValueError("Unexpected routed weight gradient")
            if self.muon:
                muon_bank(w, g, self.rates, clip)
            else:
                launch(
                    w.writer,
                    g.numel(),
                    1,
                    w.master,
                    g,
                    w.m,
                    w.v,
                    scalars,
                    w.next,
                    w.peaks[:-1],
                    *w.layouts,
                )
        self.publication.publish()
        return norm
