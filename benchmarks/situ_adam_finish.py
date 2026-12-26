"""Finish delayed H128 AdamW packing with the same single CTA as Muon."""

import torch
from cutlass import Float32, cute

from rtx.kernels.mxfp8_saved import launch

from .situ_adam_pack import AdamPack, RoutedWriter
from .situ_muon_pack import Finish


class ReadPending(AdamPack):
    @cute.jit
    def encode(self, words, outer):
        return AdamPack.encode(self, words, outer * Float32(1 / 768))


class Writer(RoutedWriter):
    def __init__(self, w, gate, mode, panel=128):
        if mode != "staged":
            raise ValueError("Expected staged H128 pack")
        super().__init__(w, gate, mode, panel)
        self.writer = ReadPending(w.shape[1], w.shape[2], gate, True, panel, True)
        self.peaks = self.next.new_empty(self.peaks.numel() + 1)
        self.peaks[-1:].copy_(self.next)
        self.next = self.peaks[-1:]
        self.violation = w.new_zeros(1, dtype=torch.int32)

    @torch.no_grad()
    def step(self, g, rates):
        if (
            g.shape != self.master.shape
            or g.dtype != torch.bfloat16
            or g.data_ptr() % 8
            or rates.numel() != 4
            or rates.dtype != torch.float32
            or rates.data_ptr() % 16
            or any(
                t.device != self.master.device or not t.is_contiguous()
                for t in (g, rates)
            )
        ):
            raise ValueError("Invalid H128 AdamW update")
        # The update only reads the final word. Every warp writes its own
        # preceding summary. The next kernel publishes both factors in order.
        launch(
            self.writer,
            g.numel(),
            1,
            self.master,
            g,
            self.m,
            self.v,
            rates,
            self.next,
            self.peaks[:-1],
            *self.layouts,
        )
        launch(Finish(), g.numel() // 256, 1, self.peaks, self.outer, self.violation)
