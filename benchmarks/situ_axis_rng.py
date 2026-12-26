"""Exact per-index Philox for the single-rand compiled E32 layer.

This benchmark targets the Torch 2.15 Inductor random lowering for one
isolated compiled backward. Independent full-model graphs can batch seeds
differently. No generator, event, or device buffer is kept between calls.
"""

import cutlass
import torch
from cutlass import Float32, Int32, cute

from rtx.experimental_situ_eden import _check_buffers
from rtx.kernels.mxfp8_saved import launch, load_bf4
from rtx.kernels.nvfp4_rng import philox4x32
from rtx.kernels.situ_eden import Prepare

from .situ_down_save import Direct, DownRound, Unequal, fake_direct


@torch.library.custom_op(
    "rtx_study::draw_axis_key",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.nondeterministic_seeded,),
)
def draw_key(ref: torch.Tensor) -> torch.Tensor:
    return torch.randint(
        -(1 << 63), (1 << 63) - 1, (1,), device=ref.device, dtype=torch.int64
    ).view(torch.int32)


@draw_key.register_fake
def fake_key(ref):
    return ref.new_empty(2, dtype=torch.int32)


@cute.jit
def uniform(seed, index):
    bits = philox4x32(seed, index, 0)[0].bitcast(Int32)
    positive = bits ^ (bits >> 31)
    return positive.to(Float32) * Float32(4.6566127342e-10)


class Inline(Prepare):
    def __init__(self, t, offset):
        super().__init__("partner_z", *t.shape, pack_scales=True)
        self.offset = offset
        self._compile_key = (*self._compile_key, offset)

    @cute.jit
    def sample(self, uniforms, index):
        return uniform(uniforms, index)

    @cute.jit
    def round_word(self, tmp, scale, uniforms, i):
        src = load_bf4(tmp, i)
        word = Int32(0)
        for j in cutlass.range_constexpr(4):
            coin = self.sample(uniforms, self.offset + i + j)
            val = cute.arch.fmin(src[j] / scale, Float32(448))
            exponent = cutlass.max(val.bitcast(Int32) >> 23, Int32(121))
            steps = val * ((Int32(257) - exponent) << 23).bitcast(Float32)
            whole = Int32(steps)
            code = (exponent - 121) * 8 + whole
            if coin < steps - whole.to(Float32):
                code += 1
            word |= code << (j * 8)
        return word


@torch.library.custom_op(
    "rtx_study::inline_token", mutates_args=(), device_types="cuda"
)
def down(
    g: torch.Tensor,
    index: torch.Tensor,
    unit: torch.Tensor,
    tx: torch.Tensor,
    inverse: torch.Tensor,
    key: torch.Tensor,
) -> list[torch.Tensor]:
    n, d = g.shape
    m = n * 4
    if n not in (4096, 8192) or d != 512:
        raise ValueError("Expected E32 at D512")
    _check_buffers(
        g.device,
        [g, index, unit, tx, inverse, key],
        [
            ((n, d), torch.bfloat16),
            ((m,), torch.int32),
            ((m,), torch.float32),
            ((n, d // 16), torch.bfloat16),
            ((n, 4), torch.int64),
            ((2,), torch.int32),
        ],
    )
    if (g.data_ptr() | tx.data_ptr()) % 16:
        raise ValueError("Unaligned inputs")
    q, sx, sw, fx, fw = fake_down(g, index, unit, tx, inverse, key)
    tw = sw.new_empty(sw.shape, dtype=torch.bfloat16)
    launch(
        Direct(d, m // 32, 64, 256, wide=g.data_ptr() % 32 == 0),
        m,
        d,
        g,
        unit,
        q,
        tw,
        index,
    )
    rows, cols = tx.numel() // 256, tw.numel() // 256
    peaks = fx.new_empty(2)
    launch(Unequal(), rows, cols, tx, tw, peaks.new_empty(rows + cols), peaks)
    op = DownRound(Inline(tx, 512 + tw.numel()), Inline(tw, 512), 4)
    launch(op, n, d, tx, tw, *peaks.split(1), key, key, sx, sw, fx, fw, inverse)
    return [q, sx, sw, fx, fw]


@down.register_fake
def fake_down(g, index, unit, tx, inverse, key):
    q, sx, sw, _, _ = fake_direct(g, index, unit, tx, inverse, key, key, 32)
    return [q, sx, sw, unit.new_empty(2), unit.new_empty(2)]
