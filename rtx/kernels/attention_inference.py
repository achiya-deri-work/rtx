"""Encode post-RoPE K and V together without a materialized THD copy."""

import triton
import triton.language as tl

from .qk_mxfp8_ds import _square_mx, _square_row_scales
from .qk_mxfp8_packed import _feature_mx


@triton.jit
def _encode(X, Y, S, CU, b, tile, h, length, sb, st, sh,
            H: tl.constexpr, D: tl.constexpr, M: tl.constexpr, VALUE: tl.constexpr):
    if CU is None:
        first = b * length
        base = b.to(tl.int64) * sb
        n = length
    else:
        first = tl.load(CU + b)
        n = tl.load(CU + b + 1) - first
        base = first.to(tl.int64) * st
    if tile * M >= n:
        return
    i = tile * M + tl.arange(0, M)
    d = tl.arange(0, D)
    addr = base + i.to(tl.int64) * st + h * sh
    x = tl.load(X + addr[:, None] + d[None, :], i[:, None] < n, 0.).to(tl.float32)
    if VALUE:
        y, codes = _square_mx(x, M, D)
        scales = _square_row_scales(codes, M, D)
    else:
        y, scales = _feature_mx(x, D, M)
    row = (first + i) * H + h
    tl.store(Y + row[:, None] * D + d[None, :], y, i[:, None] < n)
    tl.store(S + row[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :], scales, i[:, None] < n)


@triton.jit
def pack_kv(K, V, KD, KS, VD, VS, CU, length, kb, kt, kh, vb, vt, vh,
            H: tl.constexpr, D: tl.constexpr, M: tl.constexpr):
    tile, head, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if head < H:
        _encode(K, KD, KS, CU, b, tile, head, length, kb, kt, kh, H, D, M, False)
    else:
        _encode(V, VD, VS, CU, b, tile, head - H, length, vb, vt, vh, H, D, M, True)
