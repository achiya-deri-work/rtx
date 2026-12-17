"""On-chip SM120 MXFP8 operands for the two score-gradient products."""

import triton
import triton.language as tl

from .qk_mxfp8_attention import _wide
from .qk_prologue import _amax_bits, _mxfp8_scale


@triton.jit
def _square_mx(values, ROWS: tl.constexpr, COLS: tl.constexpr):
    # A single scale for each 32×32 square lets both products use the
    # same rounded bytes. The logical scales stay compact until the MMA.
    blocks = values.reshape(ROWS // 32, 32, COLS // 32, 32)
    magnitudes = blocks.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    amax = tl.max(tl.max(magnitudes, 3), 1)
    reciprocal, codes = _mxfp8_scale(amax)
    codes = tl.where(amax == 0, 127, codes).to(tl.uint8)
    return (blocks * reciprocal[:, None, :, None]).reshape(ROWS, COLS).to(tl.float8e4nv), codes


@triton.jit
def _square_row_scales(codes, ROWS: tl.constexpr, COLS: tl.constexpr):
    # tl.dot_scaled expects one scale per non-contracted row and K group.
    return tl.broadcast_to(codes[:, None, :], (ROWS // 32, 32, COLS // 32)).reshape(ROWS, COLS // 32)


@triton.jit
def _token_mx(values, ROWS: tl.constexpr, D: tl.constexpr):
    # The dK and dQ right operands contract tokens. Each feature column
    # has its own scale for every group of 32 sequence-local tokens.
    blocks = tl.trans(values.to(tl.float32)).reshape(D, ROWS // 32, 32)
    reciprocal, codes = _mxfp8_scale(_amax_bits(blocks))
    encoded = (blocks * reciprocal[:, :, None]).reshape(D, ROWS).to(tl.float8e4nv)
    return tl.trans(encoded), codes


@triton.jit
def _score_operand(data, scales, scale_base, start, end, head, HEADS: tl.constexpr,
                   ROWS: tl.constexpr, D: tl.constexpr, DIRECT_EXPONENT: tl.constexpr,
                   SQUARE: tl.constexpr):
    if SQUARE:
        # The prologue repeats each square's code in its 32 token rows for
        # QK. Load the first valid row and expand it across feature columns.
        first = start + tl.arange(0, ROWS // 32) * 32
        row = (first * HEADS + head) * (D // 32)
        group = tl.arange(0, D // 32)
        codes = tl.load(scale_base + row[None, :] + group[:, None], first[None, :] < end, 127)
        return data, _square_row_scales(codes, D, ROWS)
    return _token_mx(_wide(data, scales, ROWS, D, DIRECT_EXPONENT), ROWS, D)


@triton.jit
def _score_gradients_mx(ds, q, qs, k, ks, dk, M: tl.constexpr, N: tl.constexpr,
                        DIRECTIONAL: tl.constexpr = False):
    if DIRECTIONAL:
        # Two independent contractions, each with 1x32 groups on its own K axis.
        ds_q, scale_q = _token_mx(tl.trans(ds), N, M)
        ds_k, scale_k = _token_mx(ds, M, N)
        dq = tl.dot_scaled(tl.trans(ds_q), scale_q, "e4m3", k, ks, "e4m3")
        dk = tl.dot_scaled(tl.trans(ds_k), scale_k, "e4m3", q, qs, "e4m3", acc=dk)
        return dq, dk
    ds, scales = _square_mx(ds, M, N)
    scale_q = _square_row_scales(scales, M, N)
    scale_k = _square_row_scales(tl.trans(scales), N, M)
    dq = tl.dot_scaled(ds, scale_q, "e4m3", k, ks, "e4m3")
    dk = tl.dot_scaled(tl.trans(ds), scale_k, "e4m3", q, qs, "e4m3", acc=dk)
    return dq, dk
