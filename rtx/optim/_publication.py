"""Grouped H128/H256 expert updates with delayed outer scales and direct two-axis writes."""

import math

import torch

from ..kernels.expert_muon import FullMomentum
from ..kernels.expert_publication import (
    AdamPack,
    Directional,
    MuonPack,
    Publication,
    ReadPending,
)
from ..kernels.mxfp8_saved import launch
from . import _gram


class Bank:
    def __init__(self, p, master, gate, muon, peaks, outer, flag):
        self.master = master
        e, r, c = p.shape
        self.mode = "double" if muon else "staged"
        self.pack = Directional(r, c, gate, True, 128)
        self.writer = (
            MuonPack(
                down=not gate,
                width=max(r, c),
                hidden=r // 2 if gate else c,
                stages=3,
                single_barrier=True,
                publish_unroll=8,
                codec=AdamPack(r, c, gate, True, 128),
                fit_unroll=2,
            )
            if muon
            else ReadPending(r, c, gate, True, 128, True)
        )
        n = p.numel()
        self.payload = p.new_empty(n + n // 8, dtype=torch.uint8)
        f, b, s, t = self.payload.split([n // 2, n // 2, n // 16, n // 16])
        self.layouts = (
            f.view(e * r, c // 2),
            s.view(torch.float8_e4m3fn).view(e * r, c // 16),
            b.view(e * c, r // 2),
            t.view(torch.float8_e4m3fn).view(e * c, r // 16),
        )
        self.peaks = peaks
        self.next = peaks[-1:]
        self.outer = outer
        self.violation = flag
        self.recover()

    def encode(self, w):
        launch(self.pack, w.numel() // w.size(-1), w.size(-1), w, self.outer, *self.layouts)

    def recover(self):
        rounded = self.master.bfloat16()
        top = rounded.abs().amax().float().clamp_min_(1e-20)
        if not math.isfinite(top.item()):
            raise FloatingPointError("Nonfinite routed master. Restore the last checkpoint.")
        self.next.copy_(top)
        torch.mul(self.next, 1 / 768, out=self.outer)
        self.encode(rounded)
        self.violation.zero_()


class Group:
    """A homogeneous run of alternating gate/up and down FP32 masters."""

    def __init__(self, entries, muon):
        self.muon = muon
        self.schedule = None
        count = len(entries)
        if not count or count % 2:
            raise ValueError("Expected gate/up and down pairs")
        first = entries[1][1]
        e, d, h = first.shape
        if d not in (512, 768, 1024) or h not in (128, 256) or not 0 < e * 2 * h * d < 2**30:
            raise ValueError("Expected H128 or H256 and D512, 768 or 1024")
        n = first.numel() // (1024 if muon else 256)
        chunk = 1024 if muon else 2048
        if n % (4 * chunk):
            chunk = 0
        self.kernel = Publication(n, chunk)
        self.peaks = first.new_empty(count // 2 * (3 * n + 8))
        self.scratch = first.new_empty(count // 2 * (3 * n // chunk) if chunk else 1)
        self.outer = first.new_empty(count)
        self.flags = first.new_zeros((count, 4), dtype=torch.int32)
        self.writers = []
        start = 0
        for i, (p, master) in enumerate(entries):
            if (
                master.shape != ((e, 2 * h, d) if i % 2 == 0 else (e, d, h))
                or master.dtype != torch.float32
                or not master.is_cuda
                or master.device != first.device
                or not master.is_contiguous()
                or master.data_ptr() % 16
                or p.shape != master.shape
                or p.device != master.device
                or p.dtype != torch.bfloat16
            ):
                raise ValueError("Expected homogeneous aligned expert banks")
            end = start + n * (2 - i % 2) + 1
            bank = Bank(
                p,
                master,
                i % 2 == 0,
                muon,
                self.peaks[start:end],
                self.outer[i : i + 1],
                self.flags[i, :1],
            )
            self.writers.append((p, bank))
            start = end + 3

    def operands(self, i):
        (_, a), (_, b) = self.writers[2 * i : 2 * i + 2]
        return (self.outer[2 * i : 2 * i + 2], *a.layouts, *b.layouts)

    def check_gradients(self):
        for p, w in self.writers:
            g = p.grad
            if (
                g is None
                or g.dtype != torch.bfloat16
                or not g.is_contiguous()
                or g.data_ptr() % 8
                or g.shape != w.master.shape
            ):
                raise RuntimeError(
                    "Delayed publication requires every bank gradient, contiguous and aligned"
                )

    def advance(self, clip, rates):
        if self.schedule is not None and torch.cuda.is_current_stream_capturing():
            from ._muon_schedule import advance

            return advance(self, clip, rates, self.schedule, self.worker)
        for p, w in self.writers:
            g = p.grad
            if self.muon:
                look = torch.empty_like(g)
                launch(FullMomentum(), g.numel(), 1, w.m, g, clip, look)
                x = look.view(-1, w.writer.hidden, g.shape[-1]) if w.pack.gate else look
                _gram.symmetric(
                    x,
                    w.master,
                    w.payload,
                    rates,
                    writer=w.writer,
                    peaks=w.peaks,
                    gram=getattr(w, "gram", None),
                )
            else:
                launch(
                    w.writer,
                    g.numel(),
                    1,
                    w.master,
                    g,
                    w.m,
                    w.v,
                    rates,
                    w.next,
                    w.peaks[:-1],
                    *w.layouts,
                )
        launch(self.kernel, len(self.writers), 1, self.peaks, self.scratch, self.outer, self.flags)

    def state_dict(self):
        return torch.stack((self.outer, torch.cat([w.next for _, w in self.writers])))

    def validate(self, state):
        if (
            not isinstance(state, torch.Tensor)
            or state.shape != (2, len(self.writers))
            or state.dtype != torch.float32
            or not bool((state.isfinite() & (state > 0)).all())
        ):
            raise ValueError("Invalid delayed expert scales")
        if not bool((state[1] <= 1792 * state[0]).all()):
            raise ValueError("Saved expert peaks exceed the published scale range")

    def restore(self, state):
        self.outer.copy_(state[0])
        for i, (_, w) in enumerate(self.writers):
            w.next.copy_(state[1, i])
            w.encode(w.master.bfloat16())
        self.flags.zero_()
