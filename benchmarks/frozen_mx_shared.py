"""Packed MXFP8 SiTU comparator for the D512 or D768, H512 or H768 shared expert."""

from dataclasses import replace

import torch
from torch import Tensor, nn

from rtx import _mlp_forward
from rtx.experimental_mxfp8_glu import _key, _policy, _validate_buffers
from rtx.fp4 import _check_sm12x

TILES = ("128x64", "64x64", "128x128")
WIDTH = 768
FP8 = torch.float8_e4m3fn


ROWS = (128, 512, 1024, 2048, 4096, 8192, 32768)


def config(rows, tile, hidden=WIDTH, width=WIDTH):
    if (
        tile not in TILES
        or rows not in ROWS
        or (width, hidden) not in ((512, 512), (768, 512), (768, 768))
    ):
        raise ValueError("Expected a D512 or D768 trained SiTU inference shape")
    args = (8192, width, hidden, width, tile)
    if reason := _mlp_forward._rejection(_key(*args), rows, 2 * hidden, width, width):
        raise ValueError(reason)
    c = _policy(*args)
    gu = c.gate_prequant
    if (c.gate_backend, c.down_backend) != ("prequant", "prequant") or any(
        q.scale_layout != "row_major"
        for q in (gu.quant, gu.resolved_weight_quant(), c.down_quant)
    ):
        raise ValueError("Expected two row-major prequantized products")
    return c


@torch.library.custom_op(
    "rtx_experimental::study_frozen_mx_shared",
    mutates_args=("buffers",),
    device_types="cuda",
)
def _shared(x: Tensor, weights: list[Tensor], buffers: list[Tensor], tile: str) -> None:
    from rtx.kernels.mxfp8 import MXFP8Problem
    from rtx.kernels.mxfp8_gemm import compile_mxfp8_gemm
    from rtx.kernels.mxfp8_glu_prequant import compile_prequant_glu
    from rtx.kernels.mxfp8_quant import compile_mxfp8_quant

    m, d = x.shape
    h = weights[2].shape[1]
    c = config(m, tile, h, d)
    _check_sm12x(x.device)
    _validate_buffers(
        x,
        [x, *weights, *buffers],
        [
            ((m, d), torch.bfloat16),
            ((2 * h, d), FP8),
            ((2 * h, d // 32), torch.uint8),
            ((d, h), FP8),
            ((d, h // 32), torch.uint8),
            ((m, d), FP8),
            ((m, d // 32), torch.uint8),
            ((m, h), FP8),
            ((m, h // 32), torch.uint8),
            ((m, d), torch.bfloat16),
        ],
    )
    g, sg, b, sb = weights
    q, sq, z, sz, y = buffers
    conf = c.gate_prequant
    gemm = replace(conf.gemm, glu_silu_math=c.gate_up.glu_silu_math)
    with torch.cuda.device(x.device):
        compile_mxfp8_quant(m, d, conf.quant, _byte_scales=True)(x, q, sq)
        compile_prequant_glu(
            MXFP8Problem(m, 2 * h, d), gemm, "situ", "mxfp8", _byte_scales=True
        )(q, g, sq, sg, z, sz)
        compile_mxfp8_gemm(MXFP8Problem(m, d, h), c.down_gemm, _byte_scales=True)(
            z, b, sz, sb, y
        )


@_shared.register_fake
def _fake(x, weights, buffers, tile):
    pass


class FrozenMXShared(nn.Module):
    """Use the existing fused SiTU product and only quantize the two weights once."""

    @torch.no_grad()
    def __init__(self, gu, down):
        super().__init__()
        from rtx.kernels.mxfp8_quant import compile_mxfp8_quant

        _check_sm12x(gu.device)
        self.h = down.shape[1]
        c = config(8192, TILES[0], self.h, down.shape[0])
        _validate_buffers(
            gu,
            [gu, down],
            [
                ((2 * self.h, down.shape[0]), torch.bfloat16),
                ((down.shape[0], self.h), torch.bfloat16),
            ],
        )
        with torch.cuda.device(gu.device):
            for name, w, quant in (
                ("g", gu, c.gate_prequant.resolved_weight_quant()),
                ("b", down, c.down_quant),
            ):
                q = torch.empty_like(w, dtype=FP8)
                s = w.new_empty((w.shape[0], w.shape[1] // 32), dtype=torch.uint8)
                compile_mxfp8_quant(
                    *w.shape, quant, interleave_rows=name == "g", _byte_scales=True
                )(w, q, s)
                self.register_buffer(name, q)
                self.register_buffer("s" + name, s)
        self.eval()

    def forward(self, x, tile="128x64"):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Inference only")
        m, d = x.shape
        q = x.new_empty((m, d), dtype=FP8)
        s = x.new_empty((m, d // 32), dtype=torch.uint8)
        y = torch.empty_like(x)
        _shared(
            x,
            [self.g, self.sg, self.b, self.sb],
            [
                q,
                s,
                x.new_empty((m, self.h), dtype=FP8),
                x.new_empty((m, self.h // 32), dtype=torch.uint8),
                y,
            ],
            tile,
        )
        return y
