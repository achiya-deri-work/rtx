"""E128 training-only adapter for optimizer-owned weights on the fused decoder."""

import torch
from cutlass import Float32, Int32, cute
from torch import Tensor

from rtx.experimental_situ_eden import (
    _DENSE_FIELDS,
    _alloc,
    _arguments,
    _DenseRotationPlan,
    _SiTU,
)
from rtx.experimental_situ_moe import _scatter_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_bank_peaks import MixedPeaks
from rtx.kernels.situ_eden_peaks import _block_max
from rtx.kernels.situ_grouped_scatter import WarpScatter

from . import compare_situ_published_model as job
from .situ_adam_pack import RoutedWriter
from .situ_muon_pack import MuonWriter


class SharedPeaks(MixedPeaks):
    # No routed summaries are consumed.
    @property
    def summaries(self):
        return 0

    @cute.jit
    def __call__(self, x, args, m: Int32, width: Int32, stream):
        self.scan(x, args[:7], m).launch(
            grid=((m + 2 * self.h + self.k) // 4, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )
        self.factors(args[6], args[7], args[8], args[9], args[10], m).launch(
            grid=(3, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def factors(self, partial, f, df, gate, down, m: Int32):
        idx = cute.arch.block_idx()[0]
        lo, hi = Int32(0), m
        if idx == 1:
            lo, hi = m, m + 2 * self.h
        if idx == 2:
            lo, hi = m + 2 * self.h, m + 2 * self.h + self.k
        top = _block_max(partial, lo, hi)
        if cute.arch.thread_idx()[0] == 0:
            scale = cute.arch.fmax(
                top.bitcast(Float32), Float32(1e-20), nan=True
            ) * Float32(1 / 1536)
            if idx == 0:
                f[0] = scale
                f[1] = gate[0]
                f[2] = Float32(1 / 16)
                f[3] = down[0]
                df[0] = scale
                df[2] = Float32(1 / 16)
            elif idx == 1:
                df[1] = scale
            else:
                df[3] = scale


@torch.library.custom_op(
    "rtx_study::situ_shared_scatter", mutates_args=(), device_types="cuda"
)
def prepare(
    x: Tensor, sg: Tensor, sd: Tensor, inverse: Tensor, gate: Tensor, down: Tensor
) -> list[Tensor]:
    from rtx.experimental_situ_eden import _check_buffers

    n, d = x.shape
    if (n, d) != (32768, 768):
        raise ValueError("Expected E128 training input")
    _check_buffers(
        x.device,
        [x, sg, sd, inverse, gate, down],
        [
            ((n, d), torch.bfloat16),
            ((1024, d), torch.bfloat16),
            ((d, 512), torch.bfloat16),
            ((n, 4), torch.int64),
            ((1,), torch.float32),
            ((1,), torch.float32),
        ],
    )
    if any(t.data_ptr() % 16 for t in (x, sg, sd)):
        raise ValueError("Expected aligned banks")
    outputs = _fake(x, sg, sd, inverse, gate, down)
    r, ones, f, df, *scatter = outputs
    scratch = r.new_empty(n + ones.numel())
    launch(
        SharedPeaks(d, 512, d, 0.5, True, True, 128),
        n,
        d,
        x,
        sg,
        sd,
        x,
        x,
        r,
        ones,
        scratch,
        f,
        df,
        gate,
        down,
    )
    launch(WarpScatter(d, 4), n, d, x, f, r, inverse, *scatter)
    return outputs


@prepare.register_fake
def _fake(x, sg, sd, inverse, gate, down):
    r = gate.new_empty(x.shape[0])
    f = gate.new_empty(4)
    return [
        r,
        gate.new_empty(1792),
        f,
        gate.new_empty(4),
        *_scatter_fake(x, f, r, inverse),
        *_alloc(x, *x.shape),
    ]


def forward(self, x):
    z = x.flatten(0, 1)
    ids, v, inverse = self.route(z)
    gate, down, *layouts = self.published_weights
    sg, sd = self.shared_gate_up, self.shared_down
    _, dense = _arguments(z, sg, sd, 0.5, 16, False, self.shared_schedule)
    dense = _DenseRotationPlan(**{key: getattr(dense, key) for key in _DENSE_FIELDS})
    with torch.no_grad():
        r, ones, f, df, *scatter = prepare(z, sg, sd, inverse, gate, down)
    plan = self.plan.plan(
        rotation_size=16, square_weights=True, graph_cast=self.graph_cast
    )
    routed = _SiTU.apply(
        z,
        self.gate_up,
        self.down,
        0.5,
        plan,
        False,
        None,
        ids,
        v,
        inverse,
        "hidden",
        self.plan.dx_panel,
        self.plan.reverse_x,
        r,
        f,
        *layouts,
        *scatter[:4],
    )
    shared = _SiTU.apply(
        z,
        sg,
        sd,
        0.5,
        dense,
        False,
        None,
        None,
        None,
        None,
        "output",
        0,
        False,
        r,
        ones,
        df,
        *scatter[4:],
    )
    return (routed + shared.float()).bfloat16().view_as(x)


class PackedUpdate(job.Update):
    """Rebind both routed autograd leaves per block before the first compilation."""

    @torch.no_grad()
    def __init__(self, model, opt, *args, **kwargs):
        super().__init__(model, opt, *args, **kwargs)
        self.writers = []
        assert len(self.banks) == 2 * len(model.layers)
        for i, layer in enumerate(model.layers):
            bank = layer.mlp
            assert bank.publish and bank.share_input == "codes" and bank.graph_cast
            assert bank.plan.dx_panel == bank.plan.down_panel == 128
            pair = []
            for j in range(2):
                p, m, first, second, _peak, index = self.banks[2 * i + j]
                assert index == j and p is (bank.down if j else bank.gate_up)
                writer = (
                    MuonWriter(p, j == 0, "double", 128)
                    if self.muon
                    else RoutedWriter(p, j == 0, "staged", 128)
                )
                writer.master = m
                writer.m = first
                if not self.muon:
                    writer.v = second
                p.set_(p.new_zeros(()).expand_as(p))
                assert p.untyped_storage().nbytes() == 2
                self.writers.append((p, writer))
                pair.append(writer)
            a, b = pair
            bank.published_weights = (a.outer, b.outer, *a.layouts, *b.layouts)
            del bank.gu_peak, bank.down_peak
        self.banks.clear()

    @torch.no_grad()
    def __call__(self):
        norm = super().__call__()
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        if self.muon:
            for p, w in self.writers:
                w.step(p.grad, self.rates, clip)
        else:
            rates = torch.stack(
                (
                    clip,
                    self.lr * 0.1,
                    self.lr / (1 - 0.9**self.step),
                    (1 - 0.95**self.step).sqrt(),
                )
            )
            for p, w in self.writers:
                w.step(p.grad, rates)
        return norm
