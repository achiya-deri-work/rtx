"""Exact H128 expert Muon at D512 for the captured E32 training study."""

import math
from unittest.mock import patch

import torch

from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon_apply import BF16Apply

from . import compare_situ_adam_pack as base
from . import situ_bank_finish as grouped
from . import tune_situ_prepared_layer as layer
from .situ_muon_pack import AdamPack, Directional, MuonPack, MuonWriter


class Writer(MuonWriter):
    """D512 uses the same final application and both layout fits as D768."""

    def __init__(self, w, gate, panel):
        shape = (32, 256, 512) if gate else (32, 512, 128)
        if (
            w.shape != shape
            or not w.is_cuda
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.data_ptr() % 16
            or panel not in (0, 128, 256, 512)
        ):
            raise ValueError("Expected aligned E32 H128 D512 BF16 weights")
        w = w.detach()
        e, m, k = w.shape
        n = w.numel()
        self.master = w.float()
        self.m = torch.zeros_like(self.master)
        self.model = None
        self.mode = "loop"
        self.payload = w.new_empty(n + n // 8, dtype=torch.uint8)
        f, b, s, t = self.payload.split((n // 2, n // 2, n // 16, n // 16))
        self.layouts = (
            f.view(e * m, k // 2),
            s.view(torch.float8_e4m3fn).view(e * m, k // 16),
            b.view(e * k, m // 2),
            t.view(torch.float8_e4m3fn).view(e * k, m // 16),
        )
        self.peaks = self.master.new_empty(n // 1024 + 1)
        self.next = self.peaks[-1:]
        self.next.copy_(w.abs().amax().float().clamp_min(1e-20))
        self.outer = self.next * (1 / 768)
        self.violation = w.new_zeros(1, dtype=torch.int32)
        self.pack = Directional(m, k, gate, True, panel)
        self.encode(w)
        self.gram = SymGram(
            rows=128,
            width=512,
            tall=not gate,
            bf16=True,
            stages=3,
            k_step=32,
            single_barrier=True,
        )
        self.poly = SymGram(rows=128, width=128, bf16=True, poly=True)
        self.apply = BF16Apply(
            down=not gate, width=512, hidden=128, stages=3, single_barrier=True
        )
        self.final = MuonPack(
            down=not gate,
            width=512,
            hidden=128,
            stages=3,
            single_barrier=True,
            publish_unroll=8,
            codec=AdamPack(m, k, gate, True, panel),
        )


class PerBank(base.Update):
    collect = False

    def __init__(self, initial, plan, mode, *, muon=False):
        if mode != "staged":
            raise ValueError("Expected optimizer-owned E32 graphs")
        self.muon = True
        self.banks = [
            Writer(initial[0], True, plan.dx_panel),
            Writer(initial[1], False, plan.down_panel),
        ]
        self.step = self.banks[0].master.new_zeros(())
        self.rates = self.step.new_tensor(
            [1 - 3e-4 * 0.1, -3e-4 * 0.2 * math.sqrt(512)]
        )
        if self.collect:
            self.publication = grouped.Banks(self.banks, 0)
        self.state = [self.step]
        for w in self.banks:
            self.state.extend((w.master, w.m, w.outer, w.next, *w.layouts))


class Grouped(PerBank):
    collect = True

    @torch.no_grad()
    def __call__(self, grads):
        norm = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
        )
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        self.step.add_(1.0)
        for w, g in zip(self.banks, grads, strict=True):
            grouped.muon_bank(w, g, self.rates, clip)
        self.publication.publish()
        return norm


_capture = layer.build


def build(p, specs, work, ref):
    writer = {"grouped": Grouped, "per_bank": PerBank}[p.publication]
    # The existing graph factory owns scheduling, validation and capture.
    with (
        patch.object(base, "Update", PerBank),
        patch.object(layer.writers, "Grouped", Grouped),
    ):
        result = _capture(p, specs, work, ref)
    assert type(result.opt) is writer
    return result
