"""Fused RMS normalization, affine, and split-half RoPE for one query/key branch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _amax_bits(values):
    # Positive FP32 bit patterns sort by magnitude, with all NaNs above infinity.
    return tl.max(values.to(tl.uint32, bitcast=True) & 0x7FFFFFFF, axis=2)


@triton.jit
def _mxfp8_scale(amax_bits):
    exponent = (amax_bits >> 23).to(tl.int32) - 8
    # E4M3FN tops out at 448 = 1.75 * 2**8. Increase the scale only
    # when the largest mantissa exceeds 1.75.
    round_up = (amax_bits & 0x7FFFFF) > 0x600000
    scale = tl.maximum(exponent + round_up.to(tl.int32), 1)
    invalid = amax_bits > 0x7F800000
    inverse_scale = ((254 - scale) << 23).to(tl.float32, bitcast=True)
    return tl.where(invalid, float("nan"), inverse_scale), tl.where(invalid, 255, scale).to(tl.uint8)


@triton.jit
def _forward(
    X, AFFINE, SIN, COS, OUT, SCALES, RSTD,
    TOKENS, EPS,
    X_TOKEN: tl.constexpr, X_HEAD: tl.constexpr, X_COL: tl.constexpr,
    AFFINE_HEAD: tl.constexpr, AFFINE_COL: tl.constexpr,
    SIN_TOKEN: tl.constexpr, SIN_COL: tl.constexpr,
    COS_TOKEN: tl.constexpr, COS_COL: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr, MX: tl.constexpr,
):
    # A row is one token/head pair. Keep adjacent physical rows in the same CTA.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = (row // HEADS).to(tl.int64)
    head = row % HEADS
    valid = token < TOKENS
    pair = tl.arange(0, DIM // 2)

    x_base = X + token * X_TOKEN + head.to(tl.int64) * X_HEAD
    low = tl.load(x_base[:, None] + pair[None, :] * X_COL, valid[:, None], 0).to(tl.float32)
    high = tl.load(
        x_base[:, None] + (pair[None, :] + DIM // 2) * X_COL, valid[:, None], 0,
    ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(low * low + high * high, axis=1) / DIM + EPS)
    tl.store(RSTD + row, rstd, valid)

    affine_base = AFFINE + head.to(tl.int64) * AFFINE_HEAD
    affine_low = tl.load(affine_base[:, None] + pair[None, :] * AFFINE_COL)
    affine_high = tl.load(affine_base[:, None] + (pair[None, :] + DIM // 2) * AFFINE_COL)
    low = (low * rstd[:, None]) * affine_low
    high = (high * rstd[:, None]) * affine_high

    sin = tl.load(SIN + token[:, None] * SIN_TOKEN + pair[None, :] * SIN_COL, valid[:, None], 0)
    cos = tl.load(COS + token[:, None] * COS_TOKEN + pair[None, :] * COS_COL, valid[:, None], 0)
    rotated_low = low * cos - high * sin
    rotated_high = high * cos + low * sin

    if MX:
        blocks_per_half: tl.constexpr = max(1, DIM // 64)
        block_width: tl.constexpr = min(32, DIM // 2)
        blocks_low = rotated_low.reshape(ROWS, blocks_per_half, block_width)
        blocks_high = rotated_high.reshape(ROWS, blocks_per_half, block_width)
        amax_low = _amax_bits(blocks_low)
        amax_high = _amax_bits(blocks_high)
        scale_base = SCALES + row.to(tl.int64) * (DIM // 32)
        scale_block = tl.arange(0, blocks_per_half)
        if DIM == 32:
            # Both 16-channel halves share the single 32-channel scale block.
            reciprocal_low, scale_low = _mxfp8_scale(tl.maximum(amax_low, amax_high))
            reciprocal_high = reciprocal_low
        else:
            reciprocal_low, scale_low = _mxfp8_scale(amax_low)
            reciprocal_high, scale_high = _mxfp8_scale(amax_high)
            tl.store(
                scale_base[:, None] + scale_block[None, :] + blocks_per_half,
                scale_high, valid[:, None],
            )
        tl.store(scale_base[:, None] + scale_block[None, :], scale_low, valid[:, None])
        rotated_low = (blocks_low * reciprocal_low[:, :, None]).reshape(ROWS, DIM // 2)
        rotated_high = (blocks_high * reciprocal_high[:, :, None]).reshape(ROWS, DIM // 2)

    out_base = OUT + row.to(tl.int64) * DIM
    tl.store(out_base[:, None] + pair[None, :], rotated_low, valid[:, None])
    tl.store(out_base[:, None] + pair[None, :] + DIM // 2, rotated_high, valid[:, None])


def forward(x, affine, sin, cos, eps, mx, rows, warps):
    """Return contiguous payload, E8M0 scale bytes, and FP32 inverse RMS.

    ``x`` has shape [T, H, D]. ``affine`` is FP32 [H, D], and ``sin`` and
    ``cos`` are FP32 [T, D/2]. Those inputs can have arbitrary strides.
    The scale tensor is [T, H, D/32] for MXFP8 and empty when the payload
    retains the input dtype.
    """
    tokens, heads, dim = x.shape
    if dim not in (32, 64, 128):
        raise ValueError(f"unsupported query/key head dimension: {dim}")
    if rows < 1 or rows & (rows - 1):
        raise ValueError(f"rows must be a positive power of two, got {rows}")
    if warps not in (1, 2, 4, 8):
        raise ValueError(f"unsupported warp count: {warps}")
    payload_dtype = torch.float8_e4m3fn if mx else x.dtype
    payload = torch.empty(x.shape, dtype=payload_dtype, device=x.device)
    scale_shape = (tokens, heads, dim // 32) if mx else (0,)
    scales = torch.empty(scale_shape, dtype=torch.uint8, device=x.device)
    rstd = torch.empty((tokens, heads), dtype=torch.float32, device=x.device)
    if tokens and heads:
        with torch.cuda.device_of(x):
            _forward[(triton.cdiv(tokens * heads, rows),)](
                x, affine, sin, cos, payload, scales, rstd,
                tokens, eps, *x.stride(), *affine.stride(), *sin.stride(), *cos.stride(),
                heads, dim, rows, mx, num_warps=warps, enable_fp_fusion=False,
            )
    return payload, scales, rstd


@triton.jit
def _decode_e8m0(codes):
    codes = codes.to(tl.uint32)
    extra_bits = tl.where((codes == 0) | (codes == 255), 1 << 22, 0).to(tl.uint32)
    return ((codes << 23) | extra_bits).to(tl.float32, bitcast=True)


@triton.jit
def _backward(
    DY, AFFINE, SIN, COS, RSTD, X, PAYLOAD, SCALES, DX, DA, DS, DC,
    TOKENS,
    DY_TOKEN: tl.constexpr, DY_HEAD: tl.constexpr, DY_COL: tl.constexpr,
    AFFINE_HEAD: tl.constexpr, AFFINE_COL: tl.constexpr,
    SIN_TOKEN: tl.constexpr, SIN_COL: tl.constexpr,
    COS_TOKEN: tl.constexpr, COS_COL: tl.constexpr,
    X_TOKEN: tl.constexpr, X_HEAD: tl.constexpr, X_COL: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr,
    HAS_X: tl.constexpr, MX: tl.constexpr,
    NEED_DX: tl.constexpr, NEED_AFFINE: tl.constexpr,
    NEED_SIN: tl.constexpr, NEED_COS: tl.constexpr,
):
    tile_head = tl.program_id(0)
    token = ((tile_head // HEADS) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    head = (tile_head % HEADS).to(tl.int64)
    valid = token < TOKENS
    row = token * HEADS + head
    pair = tl.arange(0, DIM // 2)
    high_col = pair + DIM // 2

    dy_base = DY + token * DY_TOKEN + head * DY_HEAD
    dy_low = tl.load(dy_base[:, None] + pair[None, :] * DY_COL, valid[:, None], 0).to(tl.float32)
    dy_high = tl.load(dy_base[:, None] + high_col[None, :] * DY_COL, valid[:, None], 0).to(tl.float32)
    sin = tl.load(SIN + token[:, None] * SIN_TOKEN + pair[None, :] * SIN_COL, valid[:, None], 0)
    cos = tl.load(COS + token[:, None] * COS_TOKEN + pair[None, :] * COS_COL, valid[:, None], 0)
    da_low = dy_low * cos + dy_high * sin
    da_high = dy_high * cos - dy_low * sin

    affine_base = AFFINE + head * AFFINE_HEAD
    affine_low = tl.load(affine_base + pair * AFFINE_COL)
    affine_high = tl.load(affine_base + high_col * AFFINE_COL)
    if HAS_X or NEED_DX:
        rstd = tl.load(RSTD + row, valid, 0)
    if MX and (not HAS_X or NEED_DX):
        y_base = PAYLOAD + row * DIM
        y_low = tl.load(y_base[:, None] + pair[None, :], valid[:, None], 0.0).to(tl.float32)
        y_high = tl.load(y_base[:, None] + high_col[None, :], valid[:, None], 0.0).to(tl.float32)
        scale_base = SCALES + row * (DIM // 32)
        scale_low = tl.load(scale_base[:, None] + pair[None, :] // 32, valid[:, None], 0)
        scale_high = tl.load(scale_base[:, None] + high_col[None, :] // 32, valid[:, None], 0)
        y_low *= _decode_e8m0(scale_low)
        y_high *= _decode_e8m0(scale_high)

    if HAS_X:
        x_base = X + token * X_TOKEN + head * X_HEAD
        x_low = tl.load(x_base[:, None] + pair[None, :] * X_COL, valid[:, None], 0).to(tl.float32)
        x_high = tl.load(x_base[:, None] + high_col[None, :] * X_COL, valid[:, None], 0).to(tl.float32)
        norm_low = x_low * rstd[:, None]
        norm_high = x_high * rstd[:, None]
    else:
        determinant = tl.where(valid[:, None], cos * cos + sin * sin, 1.0)
        a_low = tl.div_rn(y_low * cos + y_high * sin, determinant)
        a_high = tl.div_rn(y_high * cos - y_low * sin, determinant)
        norm_low = tl.div_rn(a_low, affine_low[None, :])
        norm_high = tl.div_rn(a_high, affine_high[None, :])

    if NEED_DX:
        g_low = da_low * affine_low[None, :]
        g_high = da_high * affine_high[None, :]
        if MX:
            dot = dy_low * y_low + dy_high * y_high
        else:
            dot = g_low * norm_low + g_high * norm_high
        mean_dot = tl.sum(dot, axis=1) / DIM
        dx_low = (g_low - norm_low * mean_dot[:, None]) * rstd[:, None]
        dx_high = (g_high - norm_high * mean_dot[:, None]) * rstd[:, None]
        dx_base = DX + row * DIM
        tl.store(dx_base[:, None] + pair[None, :], dx_low, valid[:, None])
        tl.store(dx_base[:, None] + high_col[None, :], dx_high, valid[:, None])

    if NEED_AFFINE:
        low = tl.sum(tl.where(valid[:, None], da_low * norm_low, 0), axis=0)
        high = tl.sum(tl.where(valid[:, None], da_high * norm_high, 0), axis=0)
        da_base = DA + tile_head.to(tl.int64) * DIM
        tl.store(da_base + pair, low)
        tl.store(da_base + high_col, high)

    if NEED_SIN or NEED_COS:
        weighted_low = norm_low * affine_low[None, :]
        weighted_high = norm_high * affine_high[None, :]
        table_offset = row[:, None] * (DIM // 2) + pair[None, :]
        if NEED_SIN:
            tl.store(DS + table_offset, dy_high * weighted_low - dy_low * weighted_high, valid[:, None])
        if NEED_COS:
            tl.store(DC + table_offset, dy_low * weighted_low + dy_high * weighted_high, valid[:, None])


def backward(
    dy, affine, sin, cos, rstd, x=None, payload=None, scales=None, *,
    need_dx=True, need_affine=True, need_sin=False, need_cos=False,
    input_dtype=None, rows=32, warps=4,
):
    """Return gradients for source, affine, sine, and cosine in that order.

    The inverse RMS and optional payload and scales use the contiguous layouts
    from ``forward``. Output-only MXFP8 requires invertible affine and RoPE.
    Unrequested gradients are None. All reductions accumulate in FP32.
    """
    tokens, heads, dim = dy.shape
    tiles = triton.cdiv(tokens, rows)
    if input_dtype is None:
        input_dtype = x.dtype if x is not None else dy.dtype
    dx = dy.new_empty(dy.shape, dtype=input_dtype) if need_dx else None
    partial_affine = dy.new_empty((tiles, heads, dim), dtype=torch.float32) if need_affine else None
    table_shape = (tokens, heads, dim // 2)
    partial_sin = dy.new_empty(table_shape, dtype=torch.float32) if need_sin else None
    partial_cos = dy.new_empty(table_shape, dtype=torch.float32) if need_cos else None
    if tiles and heads and (need_dx or need_affine or need_sin or need_cos):
        with torch.cuda.device_of(dy):
            _backward[(tiles * heads,)](
                dy, affine, sin, cos, rstd, x, payload, scales, dx, partial_affine, partial_sin, partial_cos,
                tokens, *dy.stride(), *affine.stride(), *sin.stride(), *cos.stride(),
                *(x.stride() if x is not None else (0, 0, 0)),
                heads, dim, rows, x is not None, payload is not None,
                need_dx, need_affine, need_sin, need_cos,
                num_warps=warps, enable_fp_fusion=False,
            )
    return (
        dx,
        partial_affine.sum(0) if need_affine else None,
        partial_sin.sum(1) if need_sin else None,
        partial_cos.sum(1) if need_cos else None,
    )
