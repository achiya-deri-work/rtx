"""Fused RMS normalization, affine, and split-half RoPE for one query/key branch."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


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
def _residual_exponent(p):
    # E4M3 spacing is constant below its first normal binade.
    return tl.maximum((p.to(tl.int32, bitcast=True) >> 23) & 255, 121)


@triton.jit
def _residual_code(y):
    p = y.to(tl.float8e4nv).to(tl.float32)
    # Symmetric nearest rounding in units of 1/16 of the local E4M3 step.
    inv = ((261 - _residual_exponent(p)) << 23).to(tl.float32, bitcast=True)
    code = libdevice.rint((y - p) * inv).to(tl.int32)
    return tl.maximum(-7, tl.minimum(7, code)) + 8


@triton.jit
def _refine(p, code):
    unit = ((_residual_exponent(p) - 7) << 23).to(tl.float32, bitcast=True)
    return p + (code.to(tl.int32) - 8) * unit


@triton.jit
def _store_forward(OUT, SCALES, row, valid, rotated_low, rotated_high,
                   DIM: tl.constexpr, ROWS: tl.constexpr, MX: tl.constexpr, RESIDUAL=None):
    if MX:
        blocks_per_half: tl.constexpr = max(1, DIM // 64)
        block_width: tl.constexpr = min(32, DIM // 2)
        blocks_low = rotated_low.reshape(ROWS, blocks_per_half, block_width)
        blocks_high = rotated_high.reshape(ROWS, blocks_per_half, block_width)
        amax_low = _amax_bits(blocks_low)
        amax_high = _amax_bits(blocks_high)
        scale_block = tl.arange(0, blocks_per_half)
        if DIM == 32:
            # Both 16-channel halves share the single 32-channel scale block.
            reciprocal_low, scale_low = _mxfp8_scale(tl.maximum(amax_low, amax_high))
            reciprocal_high = reciprocal_low
        else:
            reciprocal_low, scale_low = _mxfp8_scale(amax_low)
            reciprocal_high, scale_high = _mxfp8_scale(amax_high)
        if SCALES is not None:
            scale_base = SCALES + row.to(tl.int64) * (DIM // 32)
            if DIM != 32:
                tl.store(scale_base[:, None] + scale_block[None, :] + blocks_per_half,
                         scale_high, valid[:, None])
            tl.store(scale_base[:, None] + scale_block[None, :], scale_low, valid[:, None])
        rotated_low = (blocks_low * reciprocal_low[:, :, None]).reshape(ROWS, DIM // 2)
        rotated_high = (blocks_high * reciprocal_high[:, :, None]).reshape(ROWS, DIM // 2)

    if RESIDUAL is not None:
        bits = _residual_code(rotated_low) | (_residual_code(rotated_high) << 4)
        addr = RESIDUAL + row.to(tl.int64) * (DIM // 2)
        tl.store(addr[:, None] + tl.arange(0, DIM // 2)[None, :], bits, valid[:, None])
    if OUT is not None:
        pair = tl.arange(0, DIM // 2)
        out_base = OUT + row.to(tl.int64) * DIM
        tl.store(out_base[:, None] + pair[None, :], rotated_low, valid[:, None])
        tl.store(out_base[:, None] + pair[None, :] + DIM // 2, rotated_high, valid[:, None])


@triton.jit
def _token_offset(token, LENGTH: tl.constexpr, BATCH_STRIDE: tl.constexpr, TOKEN_STRIDE: tl.constexpr):
    if LENGTH == 0 or BATCH_STRIDE == LENGTH * TOKEN_STRIDE:
        return token * TOKEN_STRIDE
    return (token // LENGTH) * BATCH_STRIDE + (token % LENGTH) * TOKEN_STRIDE


@triton.jit
def _forward(
    X, AFFINE, SIN, COS, OUT, SCALES, RSTD,
    TOKENS, EPS,
    X_TOKEN: tl.constexpr, X_HEAD: tl.constexpr, X_COL: tl.constexpr,
    AFFINE_HEAD: tl.constexpr, AFFINE_COL: tl.constexpr,
    SIN_TOKEN: tl.constexpr, SIN_COL: tl.constexpr,
    COS_TOKEN: tl.constexpr, COS_COL: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr, MX: tl.constexpr,
    LENGTH: tl.constexpr = 0, X_BATCH: tl.constexpr = 0,
    SIN_BATCH: tl.constexpr = 0, COS_BATCH: tl.constexpr = 0,
    RESIDUAL=None,
):
    # A row is one token/head pair. Keep adjacent physical rows in the same CTA.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = (row // HEADS).to(tl.int64)
    head = row % HEADS
    valid = token < TOKENS
    pair = tl.arange(0, DIM // 2)

    x_base = X + _token_offset(token, LENGTH, X_BATCH, X_TOKEN) + head.to(tl.int64) * X_HEAD
    low = tl.load(x_base[:, None] + pair[None, :] * X_COL, valid[:, None], 0).to(tl.float32)
    high = tl.load(
        x_base[:, None] + (pair[None, :] + DIM // 2) * X_COL, valid[:, None], 0,
    ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(low * low + high * high, axis=1) / DIM + EPS)
    if RSTD is not None:
        tl.store(RSTD + row, rstd, valid)

    affine_base = AFFINE + head.to(tl.int64) * AFFINE_HEAD
    affine_low = tl.load(affine_base[:, None] + pair[None, :] * AFFINE_COL)
    affine_high = tl.load(affine_base[:, None] + (pair[None, :] + DIM // 2) * AFFINE_COL)
    low = (low * rstd[:, None]) * affine_low
    high = (high * rstd[:, None]) * affine_high

    sin = tl.load(SIN + _token_offset(token, LENGTH, SIN_BATCH, SIN_TOKEN)[:, None] + pair[None, :] * SIN_COL, valid[:, None], 0)
    cos = tl.load(COS + _token_offset(token, LENGTH, COS_BATCH, COS_TOKEN)[:, None] + pair[None, :] * COS_COL, valid[:, None], 0)
    _store_forward(OUT, SCALES, row, valid, low * cos - high * sin,
                   high * cos + low * sin, DIM, ROWS, MX, RESIDUAL)


@triton.jit
def _tile_coordinates(TOKENS, HEADS: tl.constexpr, ROWS: tl.constexpr, HEAD_TILE: tl.constexpr):
    head_groups: tl.constexpr = triton.cdiv(HEADS, HEAD_TILE)
    tile = tl.program_id(0) // head_groups
    group = tl.program_id(0) % head_groups
    token = (tile * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    head = (group * HEAD_TILE + tl.arange(0, HEAD_TILE)).to(tl.int64)
    row = (token[:, None] * HEADS + head[None, :]).reshape(ROWS * HEAD_TILE)
    valid = ((token[:, None] < TOKENS) & (head[None, :] < HEADS)).reshape(ROWS * HEAD_TILE)
    return tile, group, token, head, row, valid


@triton.jit
def _prepare_affine(AFFINE, LOG_GAIN, EFFECTIVE,
                    AFFINE_HEAD: tl.constexpr, AFFINE_COL: tl.constexpr,
                    GAIN_HEAD: tl.constexpr, DIM: tl.constexpr):
    head = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, DIM)
    weight = tl.load(AFFINE + head * AFFINE_HEAD + col * AFFINE_COL)
    gain = tl.exp(tl.load(LOG_GAIN + head * GAIN_HEAD))
    tl.store(EFFECTIVE + head * DIM + col, weight * gain)


@triton.jit
def _forward_grouped(
    X, AFFINE, LOG_GAIN, SIN, COS, OUT, SCALES, RSTD, TOKENS, EPS,
    X_TOKEN: tl.constexpr, X_HEAD: tl.constexpr, X_COL: tl.constexpr,
    AFFINE_COL: tl.constexpr, GAIN_HEAD: tl.constexpr,
    SIN_TOKEN: tl.constexpr, SIN_COL: tl.constexpr,
    COS_TOKEN: tl.constexpr, COS_COL: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr,
    HEAD_TILE: tl.constexpr, MX: tl.constexpr, FOLD: tl.constexpr,
    LENGTH: tl.constexpr, X_BATCH: tl.constexpr, SIN_BATCH: tl.constexpr, COS_BATCH: tl.constexpr,
    RESIDUAL=None,
):
    _, _, token, head, row, valid = _tile_coordinates(TOKENS, HEADS, ROWS, HEAD_TILE)
    lanes: tl.constexpr = ROWS * HEAD_TILE
    pair = tl.arange(0, DIM // 2)
    x_offset = (_token_offset(token, LENGTH, X_BATCH, X_TOKEN)[:, None] + head[None, :] * X_HEAD).reshape(lanes)
    x_pair = X + x_offset[:, None] + pair[None, :] * X_COL
    low = tl.load(x_pair, valid[:, None], 0).to(tl.float32)
    high = tl.load(x_pair + (DIM // 2) * X_COL, valid[:, None], 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(low * low + high * high, axis=1) / DIM + EPS)
    if RSTD is not None:
        tl.store(RSTD + row, rstd, valid)

    if LOG_GAIN is not None:
        gain = tl.exp(tl.load(LOG_GAIN + head * GAIN_HEAD, head < HEADS, 0))
        rstd = (rstd.reshape(ROWS, HEAD_TILE) * gain[None, :]).reshape(lanes)
    low = (low * rstd[:, None]).reshape(ROWS, HEAD_TILE, DIM // 2)
    high = (high * rstd[:, None]).reshape(ROWS, HEAD_TILE, DIM // 2)

    w_low = tl.load(AFFINE + pair * AFFINE_COL)
    w_high = tl.load(AFFINE + (pair + DIM // 2) * AFFINE_COL)
    sin = tl.load(SIN + _token_offset(token, LENGTH, SIN_BATCH, SIN_TOKEN)[:, None] + pair[None, :] * SIN_COL, (token < TOKENS)[:, None], 0)
    cos = tl.load(COS + _token_offset(token, LENGTH, COS_BATCH, COS_TOKEN)[:, None] + pair[None, :] * COS_COL, (token < TOKENS)[:, None], 0)
    if FOLD:
        # Each position's four affine/RoPE coefficients serve every head in the tile.
        p, q = cos * w_low[None, :], sin * w_high[None, :]
        u, v = sin * w_low[None, :], cos * w_high[None, :]
    else:
        low = low * w_low[None, None, :]
        high = high * w_high[None, None, :]
        p, q, u, v = cos, sin, sin, cos
    rotated_low = (low * p[:, None, :] - high * q[:, None, :]).reshape(lanes, DIM // 2)
    rotated_high = (low * u[:, None, :] + high * v[:, None, :]).reshape(lanes, DIM // 2)
    _store_forward(OUT, SCALES, row, valid, rotated_low, rotated_high, DIM, lanes, MX, RESIDUAL)


def forward(x, affine, sin, cos, eps, mx, rows, warps, *, log_gain=None, form="baseline", head_tile=1, out=None,
            refined=False):
    """Return contiguous payload, E8M0 scale bytes, and FP32 inverse RMS.

    ``x`` has shape [T, H, D] or [B, S, H, D]. ``affine`` is FP32 [H, D], and ``sin`` and
    ``cos`` are FP32 [T, D/2] or [B, S, D/2]. Those inputs can have arbitrary strides.
    Optional FP32 ``log_gain`` supplies one additional log-scale per head.
    The direct and folded forms share channel weights across a head tile.
    The scale tensor is [T, H, D/32] for MXFP8 and empty when the payload
    retains the input dtype.
    """
    heads, dim = x.shape[-2:]
    tokens = math.prod(x.shape[:-2])
    if dim not in (32, 64, 128):
        raise ValueError(f"unsupported query/key head dimension: {dim}")
    if rows < 1 or rows & (rows - 1):
        raise ValueError(f"rows must be a positive power of two, got {rows}")
    if warps not in (1, 2, 4, 8):
        raise ValueError(f"unsupported warp count: {warps}")
    if form not in ("baseline", "direct", "fold"):
        raise ValueError(f"unsupported forward form: {form}")
    if form == "baseline" and head_tile != 1:
        raise ValueError("baseline forward requires head_tile=1")
    if form != "baseline" and (head_tile < 1 or head_tile & (head_tile - 1)):
        raise ValueError(f"head_tile must be a positive power of two, got {head_tile}")
    if form != "baseline" and heads > 1 and affine.stride(0) != 0:
        raise ValueError("direct and folded forward require shared affine weights")
    if refined and not mx:
        raise ValueError("a Q/K residual requires MXFP8")
    residual = None
    if out is None:
        payload_dtype = torch.float8_e4m3fn if mx else x.dtype
        payload = torch.empty(x.shape, dtype=payload_dtype, device=x.device)
        scale_shape = (*x.shape[:-1], dim // 32) if mx else (0,)
        scales = torch.empty(scale_shape, dtype=torch.uint8, device=x.device)
        rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
        if refined:
            residual = x.new_empty((*x.shape[:-1], dim // 2), dtype=torch.uint8)
    else:
        payload, scales, rstd = out[:3]
        if refined:
            residual = out[3]
    if tokens and heads:
        batch_strides = (x.shape[1], x.stride(0), sin.stride(0), cos.stride(0)) if x.ndim == 4 else (0, 0, 0, 0)
        with torch.cuda.device_of(x):
            if form == "baseline":
                if log_gain is not None:
                    effective = torch.empty((heads, dim), dtype=torch.float32, device=x.device)
                    _prepare_affine[(heads,)](affine, log_gain, effective, *affine.stride(),
                                               log_gain.stride(0), dim, num_warps=1)
                    affine = effective
                _forward[(triton.cdiv(tokens * heads, rows),)](
                    x, affine, sin, cos, payload, scales, rstd,
                    tokens, eps, *x.stride()[-3:], *affine.stride(), *sin.stride()[-2:], *cos.stride()[-2:],
                    heads, dim, rows, mx, *batch_strides, RESIDUAL=residual, num_warps=warps, enable_fp_fusion=False,
                )
            else:
                grid = (triton.cdiv(tokens, rows) * triton.cdiv(heads, head_tile),)
                _forward_grouped[grid](
                    x, affine, log_gain, sin, cos, payload, scales, rstd,
                    tokens, eps, *x.stride()[-3:], affine.stride(1),
                    log_gain.stride(0) if log_gain is not None else 0,
                    *sin.stride()[-2:], *cos.stride()[-2:], heads, dim, rows, head_tile, mx, form == "fold",
                    *batch_strides, RESIDUAL=residual,
                    num_warps=warps, enable_fp_fusion=False,
                )
    if refined:
        return payload, scales, rstd, residual
    return payload, scales, rstd


@triton.jit
def _decode_e8m0(codes):
    codes = codes.to(tl.uint32)
    extra_bits = tl.where((codes == 0) | (codes == 255), 1 << 22, 0).to(tl.uint32)
    return ((codes << 23) | extra_bits).to(tl.float32, bitcast=True)


@triton.jit
def _backward(
    DY, AFFINE, LOG_GAIN, SIN, COS, RSTD, X, PAYLOAD, SCALES, DX, DA, DS, DC,
    TOKENS,
    DY_TOKEN: tl.constexpr, DY_HEAD: tl.constexpr, DY_COL: tl.constexpr,
    AFFINE_HEAD: tl.constexpr, AFFINE_COL: tl.constexpr, GAIN_HEAD: tl.constexpr,
    SIN_TOKEN: tl.constexpr, SIN_COL: tl.constexpr,
    COS_TOKEN: tl.constexpr, COS_COL: tl.constexpr,
    X_TOKEN: tl.constexpr, X_HEAD: tl.constexpr, X_COL: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr, HEAD_TILE: tl.constexpr,
    HAS_X: tl.constexpr, MX: tl.constexpr,
    NEED_DX: tl.constexpr, NEED_AFFINE: tl.constexpr,
    NEED_SIN: tl.constexpr, NEED_COS: tl.constexpr,
    LENGTH: tl.constexpr, DY_BATCH: tl.constexpr, X_BATCH: tl.constexpr,
    SIN_BATCH: tl.constexpr, COS_BATCH: tl.constexpr, ROUND_DY: tl.constexpr = False,
    RESIDUAL=None, DX_HEADS: tl.constexpr = 0,
):
    tile, group, token, head, row, valid = _tile_coordinates(TOKENS, HEADS, ROWS, HEAD_TILE)
    row = row.reshape(ROWS, HEAD_TILE)
    valid = valid.reshape(ROWS, HEAD_TILE)
    pair = tl.arange(0, DIM // 2)
    high_col = pair + DIM // 2

    dy_base = DY + _token_offset(token, LENGTH, DY_BATCH, DY_TOKEN)[:, None] + head[None, :] * DY_HEAD
    dy_low = tl.load(dy_base[:, :, None] + pair[None, None, :] * DY_COL, valid[:, :, None], 0).to(tl.float32)
    dy_high = tl.load(dy_base[:, :, None] + high_col[None, None, :] * DY_COL, valid[:, :, None], 0).to(tl.float32)
    sin = tl.load(SIN + _token_offset(token, LENGTH, SIN_BATCH, SIN_TOKEN)[:, None] + pair[None, :] * SIN_COL, (token < TOKENS)[:, None], 0)
    cos = tl.load(COS + _token_offset(token, LENGTH, COS_BATCH, COS_TOKEN)[:, None] + pair[None, :] * COS_COL, (token < TOKENS)[:, None], 0)
    if ROUND_DY:
        dy_low = dy_low.to(tl.bfloat16).to(tl.float32)
        dy_high = dy_high.to(tl.bfloat16).to(tl.float32)
    da_low = dy_low * cos[:, None, :] + dy_high * sin[:, None, :]
    da_high = dy_high * cos[:, None, :] - dy_low * sin[:, None, :]

    affine_base = AFFINE + head * AFFINE_HEAD
    affine_low = tl.load(affine_base[:, None] + pair[None, :] * AFFINE_COL, (head < HEADS)[:, None], 1.0)
    affine_high = tl.load(affine_base[:, None] + high_col[None, :] * AFFINE_COL, (head < HEADS)[:, None], 1.0)
    if LOG_GAIN is not None:
        gain = tl.exp(tl.load(LOG_GAIN + head * GAIN_HEAD, head < HEADS, 0))
        affine_low = affine_low * gain[:, None]
        affine_high = affine_high * gain[:, None]
    if HAS_X or NEED_DX:
        rstd = tl.load(RSTD + row, valid, 0)
    if MX and (not HAS_X or NEED_DX):
        y_base = PAYLOAD + row * DIM
        y_low = tl.load(y_base[:, :, None] + pair[None, None, :], valid[:, :, None], 0.0).to(tl.float32)
        y_high = tl.load(y_base[:, :, None] + high_col[None, None, :], valid[:, :, None], 0.0).to(tl.float32)
        if RESIDUAL is not None:
            bits = tl.load(RESIDUAL + row[:, :, None] * (DIM // 2) + pair[None, None, :],
                           valid[:, :, None], 136)
            y_low = _refine(y_low, bits & 15)
            y_high = _refine(y_high, bits >> 4)
        scale_base = SCALES + row * (DIM // 32)
        scale_low = tl.load(scale_base[:, :, None] + pair[None, None, :] // 32, valid[:, :, None], 0)
        scale_high = tl.load(scale_base[:, :, None] + high_col[None, None, :] // 32, valid[:, :, None], 0)
        y_low *= _decode_e8m0(scale_low)
        y_high *= _decode_e8m0(scale_high)

    if HAS_X:
        x_base = X + _token_offset(token, LENGTH, X_BATCH, X_TOKEN)[:, None] + head[None, :] * X_HEAD
        x_low = tl.load(x_base[:, :, None] + pair[None, None, :] * X_COL, valid[:, :, None], 0).to(tl.float32)
        x_high = tl.load(x_base[:, :, None] + high_col[None, None, :] * X_COL, valid[:, :, None], 0).to(tl.float32)
        norm_low = x_low * rstd[:, :, None]
        norm_high = x_high * rstd[:, :, None]
    else:
        determinant = tl.where((token < TOKENS)[:, None], cos * cos + sin * sin, 1.0)
        positive_det = tl.min(tl.min((determinant > 0).to(tl.int32), axis=1), axis=0)
        nonzero_affine = (affine_low != 0) & (affine_high != 0)
        nonzero_affine = tl.min(tl.min(nonzero_affine.to(tl.int32), axis=1), axis=0)
        ok = (positive_det & nonzero_affine) != 0
        tl.device_assert(ok, "MXFP8 backward needs invertible RoPE and affine; use backward_state='input'")
        a_low = tl.div_rn(y_low * cos[:, None, :] + y_high * sin[:, None, :], determinant[:, None, :])
        a_high = tl.div_rn(y_high * cos[:, None, :] - y_low * sin[:, None, :], determinant[:, None, :])
        norm_low = tl.div_rn(a_low, affine_low[None, :, :])
        norm_high = tl.div_rn(a_high, affine_high[None, :, :])

    if NEED_DX:
        g_low = da_low * affine_low[None, :, :]
        g_high = da_high * affine_high[None, :, :]
        if MX:
            dot = dy_low * y_low + dy_high * y_high
        else:
            dot = g_low * norm_low + g_high * norm_high
        mean_dot = tl.sum(dot, axis=2) / DIM
        dx_low = (g_low - norm_low * mean_dot[:, :, None]) * rstd[:, :, None]
        dx_high = (g_high - norm_high * mean_dot[:, :, None]) * rstd[:, :, None]
        dx_base = DX + (token[:, None] * DX_HEADS + head[None, :] if DX_HEADS else row) * DIM
        tl.store(dx_base[:, :, None] + pair[None, None, :], dx_low, valid[:, :, None])
        tl.store(dx_base[:, :, None] + high_col[None, None, :], dx_high, valid[:, :, None])

    if NEED_AFFINE:
        low = tl.sum(tl.where(valid[:, :, None], da_low * norm_low, 0), axis=0)
        high = tl.sum(tl.where(valid[:, :, None], da_high * norm_high, 0), axis=0)
        da_base = DA + (tile.to(tl.int64) * HEADS + head) * DIM
        tl.store(da_base[:, None] + pair[None, :], low, (head < HEADS)[:, None])
        tl.store(da_base[:, None] + high_col[None, :], high, (head < HEADS)[:, None])

    if NEED_SIN or NEED_COS:
        head_groups: tl.constexpr = triton.cdiv(HEADS, HEAD_TILE)
        weighted_low = norm_low * affine_low[None, :, :]
        weighted_high = norm_high * affine_high[None, :, :]
        table_row = token * head_groups + group
        table_offset = table_row[:, None] * (DIM // 2) + pair[None, :]
        if NEED_SIN:
            partial = tl.where(valid[:, :, None], dy_high * weighted_low - dy_low * weighted_high, 0)
            tl.store(DS + table_offset, tl.sum(partial, axis=1), (token < TOKENS)[:, None])
        if NEED_COS:
            partial = tl.where(valid[:, :, None], dy_low * weighted_low + dy_high * weighted_high, 0)
            tl.store(DC + table_offset, tl.sum(partial, axis=1), (token < TOKENS)[:, None])


def backward(
    dy, affine, sin, cos, rstd, x=None, payload=None, scales=None, *,
    need_dx=True, need_affine=True, need_sin=False, need_cos=False,
    input_dtype=None, rows=32, warps=4, log_gain=None, head_tile=1, form="baseline", out=None, round_dy=False,
    residual=None,
):
    """Return gradients for source, affine, sine, and cosine in that order.

    The inverse RMS and optional payload and scales use the contiguous layouts
    from ``forward``. Output-only MXFP8 requires invertible affine and RoPE.
    If ``log_gain`` is supplied, the affine gradient is for the effective
    weight after applying the per-head gain.
    Unrequested gradients are None. All reductions accumulate in FP32.
    """
    heads, dim = dy.shape[-2:]
    if residual is not None and (
        x is not None or payload is None or scales is None or residual.device != dy.device
        or residual.dtype != torch.uint8 or not residual.is_contiguous()
        or residual.shape != (*dy.shape[:-1], dim // 2)
    ):
        raise ValueError("expected packed Q/K correction bytes with one byte per RoPE pair")
    tokens = math.prod(dy.shape[:-2])
    if (form, head_tile == 1) not in (("baseline", True), ("grouped", False)):
        raise ValueError("backward requires baseline at head_tile=1 or grouped at head_tile>1")
    if head_tile < 1 or head_tile & (head_tile - 1):
        raise ValueError(f"head_tile must be a positive power of two, got {head_tile}")
    tiles = triton.cdiv(tokens, rows)
    head_groups = triton.cdiv(heads, head_tile)
    if input_dtype is None:
        input_dtype = x.dtype if x is not None else dy.dtype
    dx = None
    if need_dx:
        dx = dy.new_empty(dy.shape, dtype=input_dtype) if out is None else out[0]
    partial_affine = dy.new_empty((tiles, heads, dim), dtype=torch.float32) if need_affine else None
    table_shape = (tokens, head_groups, dim // 2)
    partial_sin = dy.new_empty(table_shape, dtype=torch.float32) if need_sin else None
    partial_cos = dy.new_empty(table_shape, dtype=torch.float32) if need_cos else None
    if tiles and head_groups and (need_dx or need_affine or need_sin or need_cos):
        batch_strides = (dy.shape[1], dy.stride(0), x.stride(0) if x is not None else 0,
                         sin.stride(0), cos.stride(0)) if dy.ndim == 4 else (0, 0, 0, 0, 0)
        with torch.cuda.device_of(dy):
            # Force the device check for inverse paths even with TRITON_DEBUG=0.
            # Each block validates its own pairs, avoiding a flag reduction and
            # a separate asynchronous assertion launch for each Q and K branch.
            _backward[(tiles * head_groups,)](
                dy, affine, log_gain, sin, cos, rstd, x, payload, scales,
                dx, partial_affine, partial_sin, partial_cos,
                tokens, *dy.stride()[-3:], *affine.stride(), log_gain.stride(0) if log_gain is not None else 0,
                *sin.stride()[-2:], *cos.stride()[-2:],
                *(x.stride()[-3:] if x is not None else (0, 0, 0)),
                heads, dim, rows, head_tile, x is not None, payload is not None,
                need_dx, need_affine, need_sin, need_cos,
                *batch_strides, ROUND_DY=round_dy, RESIDUAL=residual, num_warps=warps,
                enable_fp_fusion=False, debug=x is None,
            )
    if out is not None:
        if need_affine:
            torch.sum(partial_affine, dim=0, out=out[1])
        if need_sin:
            torch.sum(partial_sin, dim=1, out=out[2].view(tokens, dim // 2))
        if need_cos:
            torch.sum(partial_cos, dim=1, out=out[3].view(tokens, dim // 2))
        return out
    return (
        dx,
        partial_affine.sum(0) if need_affine else None,
        partial_sin.sum(1).view(sin.shape) if need_sin else None,
        partial_cos.sum(1).view(cos.shape) if need_cos else None,
    )


@triton.jit
def _gain_backward(
    DE, AFFINE, LOG_GAIN, DW, DG,
    DE_HEAD: tl.constexpr, DE_COL: tl.constexpr,
    AFFINE_HEAD: tl.constexpr, AFFINE_COL: tl.constexpr, GAIN_HEAD: tl.constexpr,
    DIM: tl.constexpr, NEED_WEIGHT: tl.constexpr, NEED_GAIN: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, DIM)
    grad = tl.load(DE + head * DE_HEAD + col * DE_COL)
    gain = tl.exp(tl.load(LOG_GAIN + head * GAIN_HEAD))
    if NEED_WEIGHT:
        tl.store(DW + head * DIM + col, grad * gain)
    if NEED_GAIN:
        weight = tl.load(AFFINE + head * AFFINE_HEAD + col * AFFINE_COL)
        tl.store(DG + head, tl.sum(grad * (weight * gain), axis=0))


def gain_backward(d_effective, raw_affine, log_gain, need_weight, need_gain):
    """Differentiate the effective affine with respect to its weight and log gain."""
    heads, dim = d_effective.shape
    d_weight = d_effective.new_empty((heads, dim) if need_weight else (0,))
    d_gain = d_effective.new_empty((heads,) if need_gain else (0,))
    if heads and (need_weight or need_gain):
        with torch.cuda.device_of(d_effective):
            _gain_backward[(heads,)](
                d_effective, raw_affine, log_gain, d_weight, d_gain,
                *d_effective.stride(), *raw_affine.stride(), log_gain.stride(0),
                dim, need_weight, need_gain, num_warps=1,
            )
    return d_weight, d_gain
