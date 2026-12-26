"""Experimental RHT16 in the NVFP4 forward pack only, with direct MS-EDEN backward."""

from dataclasses import dataclass

import cutlass
import torch
from cutlass import Float32, Int32, cute

from rtx.experimental_situ_eden import _aligned, _check_buffers
from rtx.fp4 import _check_sm12x
from rtx.kernels.eden_projection import PairPack
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import Codec

from .direct_scale_probe import Probe, _gemm, _pack_pair_fake


@dataclass(frozen=True)
class RotatePair(PairPack):
    fit = Codec.encode46

    @cute.jit
    def encode46(self, values, params, square: cutlass.Constexpr):
        # PairPack assigns eight BF16 values to each lane. Lanes L and L^16
        # share the same sixteen-channel sign word and the same E4M3 scale.
        outer, mask = params
        high = cute.arch.lane_idx() // 16
        bits = mask >> (8 * high)
        for i in cutlass.range_constexpr(8):
            sign = ((bits >> i) & 1) << 31
            values[i] = (values[i].bitcast(Int32) ^ sign).bitcast(Float32)
        for level in cutlass.range_constexpr(3):
            stride = 1 << level
            for j in cutlass.range_constexpr(4):
                lo = (j // stride) * (2 * stride) + j % stride
                a, b = values[lo], values[lo + stride]
                values[lo], values[lo + stride] = a + b, a - b
        coeff = (Int32(0x3F800000) | (high << 31)).bitcast(Float32)
        for i in cutlass.range_constexpr(8):
            partner = cute.arch.shuffle_sync_bfly(values[i], 16)
            values[i] = (partner + coeff * values[i]) * Float32(0.25)
        return self.fit(values, outer, False)

    @cute.kernel
    def kernel(self, x, args, m: Int32):
        w, masks, f, qx, sx, qw, sw = args
        warp = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        split = m * self.width // 256
        # Both row counts are multiples of 128, so split is a multiple
        # of the number of warps in one strip of weight tiles.
        group = (
            (warp // 64 % (self.width // 128)) * 8
            + warp % 2 * 4
            + cute.arch.lane_idx() % 4
        )
        mask = masks[group]
        fx, fw = Float32(1 / 128), Float32(1 / 1024)
        if (warp == 0) & (cute.arch.lane_idx() == 0):
            f[0], f[1] = fx, fw
        if warp < split:
            self.pack(x, qx, sx, warp, (fx, mask))
        else:
            self.pack(w, qw, sw, warp - split, (fw, mask))


@torch.library.custom_op("rtx_probe::rotate_pair", mutates_args=(), device_types="cuda")
def rotate_pair(
    x: torch.Tensor, w: torch.Tensor, masks: torch.Tensor
) -> list[torch.Tensor]:
    _check_sm12x(x.device)
    m, d = x.shape
    n = w.shape[0]
    _aligned(m, n, d)
    _check_buffers(
        x.device,
        [x, w, masks],
        [((m, d), torch.bfloat16), ((n, d), torch.bfloat16), ((d // 16,), torch.int32)],
    )
    x, w = (a if a.data_ptr() % 16 == 0 else a.clone() for a in (x, w))
    out = fake(x, w, masks)
    launch(RotatePair(d, True), m, n, x, w, masks, out[-1], *out[:4])
    return out


@rotate_pair.register_fake
def fake(x, w, masks):
    return _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, masks):
        ctx.save_for_backward(x, w)
        ctx.nearest = ctx.reserve = False
        qx, ax, qw, aw, f = rotate_pair(x, w, masks)
        return _gemm(
            qx,
            qw,
            ax,
            aw,
            f,
            "projection_wide" if w.shape[0] == 1536 else "plain",
        )

    @staticmethod
    def backward(ctx, dy):
        dx, dw, *_ = Probe.backward(ctx, dy)
        return dx, dw, None


def projection(x, w, masks):
    if x.shape[-1] != 512 or w.shape[0] not in (512, 1536):
        raise ValueError("D512 projection probe only")
    return Rotate.apply(x.view(-1, 512), w, masks).view(*x.shape[:-1], w.shape[0])
