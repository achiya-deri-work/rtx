"""Experimental QKV encoder. Retain the 4/6 choices, also try nearby E4M3 grids."""

from dataclasses import dataclass
from unittest.mock import patch

import cutlass
import torch
from cutlass import Float8E4M3FN, Float32, Int32, Uint8, cute

from rtx import experimental_eden_projection as projection
from rtx.kernels.eden_projection import PairPack
from rtx.kernels.mxfp8_saved import launch

ARMS = ("w3", "w6", "both3", "both6")


@dataclass(frozen=True)
class Neighbor(PairPack):
    mode: str

    @cute.jit
    def encode46(self, values, outer, square: cutlass.Constexpr):
        peak = self._peak(values, False)
        s6 = self._e4m3_scale(peak / (Float32(6) * outer))
        s4 = self._e4m3_scale(peak / (Float32(4) * outer))
        loss, word = self._candidate(values, s6.to(Float32) * outer, False)
        other, alt = self._candidate(values, s4.to(Float32) * outer, False)
        scale = s6.bitcast(Uint8)
        if other < loss:
            loss, scale, word = other, s4.bitcast(Uint8), alt
        # One warp handles just one operand. The flag folds at the two
        # call sites since both outer scales are compile-time constants.
        if outer <= Float32(1 / 128 if self.mode in ("both3", "both6") else 1 / 1024):
            for j in cutlass.range_constexpr(4 if self.mode in ("w6", "both6") else 1):
                base = s6
                if cutlass.const_expr(j == 1 or j == 3):
                    base = s4
                delta = -1 if cutlass.const_expr(j < 2) else 1
                code = Uint8(
                    cutlass.min(
                        Int32(126),
                        cutlass.max(Int32(8), Int32(base.bitcast(Uint8)) + delta),
                    )
                )
                factor = code.bitcast(Float8E4M3FN).to(Float32) * outer
                err, q = self._candidate(values, factor, False)
                if err < loss:
                    loss, scale, word = err, code, q
        return word, scale


@torch.library.custom_op(
    "rtx_study::neighbor_qkv", mutates_args=(), device_types="cuda"
)
def neighbor(x: torch.Tensor, w: torch.Tensor, mode: str) -> list[torch.Tensor]:
    if (
        mode not in ARMS
        or x.ndim != 2
        or w.ndim != 2
        or w.shape != (3 * x.shape[1], x.shape[1])
    ):
        raise ValueError("Expected MHA projection")
    if any(
        t.dtype != torch.bfloat16
        or t.device != x.device
        or not t.is_contiguous()
        or t.data_ptr() % 16
        or t.numel() >= 2**31
        or any(v % 128 or v < 1 for v in t.shape)
        for t in (x, w)
    ):
        raise ValueError("Expected aligned BF16")
    from rtx.fp4 import _check_sm12x

    _check_sm12x(x.device)
    out = fake(x, w, mode)
    launch(
        Neighbor(x.shape[1], True, mode),
        x.shape[0],
        w.shape[0],
        x,
        w,
        out[-1],
        *out[:4],
    )
    return out


@neighbor.register_fake
def fake(x, w, mode):
    return projection._pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)


def intervention(mode):
    if mode not in ARMS:
        raise ValueError("Unknown encoder")
    original = projection._pack_pair

    def pack(x, w, f, fixed):
        if fixed and w.shape[0] == 3 * x.shape[1]:
            return neighbor(x, w, mode)
        return original(x, w, f, fixed)

    return patch.object(projection, "_pack_pair", pack)
