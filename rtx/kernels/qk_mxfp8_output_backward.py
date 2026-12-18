"""Sequence-local MXFP8 dO and dW with invocation-owned operands and FP32 partials."""
import torch
import triton
import triton.language as tl
from torch.library import wrap_triton

from .qk_mxfp8_ds import _square_mx, _square_row_scales, _token_mx
from .qk_mxfp8_output import check_output, load_output
from .qk_mxfp8_packed import _feature_mx


@triton.jit
def _rows(CU, ROW, T: tl.constexpr, B: tl.constexpr, S: tl.constexpr):
    # Sequence i owns groups starting at floor(cu[i]/32)+i. The gap before
    # the next sequence covers its partial tile. Unused lanes map to -1.
    g = tl.program_id(0)
    i = tl.arange(0, S)
    start = tl.load(CU + i, i < B, T)
    b = tl.sum(((i < B) & (start // 32 + i <= g)).to(tl.int32), 0) - 1
    lo, hi = tl.load(CU + b), tl.load(CU + b + 1)
    r = lo + 32 * (g - lo // 32 - b) + tl.arange(0, 32)
    tl.store(ROW + g * 32 + tl.arange(0, 32), tl.where(r < hi, r, -1))


@triton.jit
def store_transpose(data, codes, Y, YS, i, j, g, P: tl.constexpr, TILE: tl.constexpr):
    tl.store(Y + j[:, None] * P + i[None, :], tl.trans(data))
    if TILE == 0:
        dst = j[:, None] * (P // 32) + g[None, :]
    else:
        # Native CuTe scales use 512 bytes per 128-token MMA tile.
        lane = (j % 32) * 16 + (j % TILE // 32) * 4
        dst = ((j[:, None] // TILE * (P // 128) + g[None, :] // 4) * 512
               + lane[:, None] + g[None, :] % 4)
    tl.store(YS + dst, codes)


@triton.jit
def _dual_dy(X, ROW, DY, DYS, Y, YS, P: tl.constexpr, E: tl.constexpr, TILE: tl.constexpr,
             M: tl.constexpr, N: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    g = tl.program_id(0) * (M // 32) + tl.arange(0, M // 32)
    r = tl.load(ROW + i)
    x = tl.load(X + r[:, None] * E + j[None, :], r[:, None] >= 0, 0.).to(tl.float32)
    # One read, independent rounding axes for dO and dW.
    a, sa = _feature_mx(x, N, M)
    tl.store(DY + i[:, None] * E + j[None, :], a)
    col = tl.program_id(1) * (N // 32) + tl.arange(0, N // 32)
    tl.store(DYS + i[:, None] * (E // 32) + col[None, :], sa)
    if Y is not None:
        b, sb = _token_mx(x, M, N)
        store_transpose(b, sb, Y, YS, i, j, g, P, TILE)


@triton.jit
def _weight(X, WT, WS, E: tl.constexpr, W: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    g = tl.program_id(0) * (M // 32) + tl.arange(0, M // 32)
    x = tl.load(X + i[:, None] * W + j[None, :])
    data, codes = _token_mx(x, M, N)
    store_transpose(data, codes, WT, WS, i, j, g, E, 0)


@triton.jit
def _fused(DY, DYS, WT, WS, ROW, O, OS, DO, DOS, DELTA, ZERO, OT, OTS, T,
           P: tl.constexpr, E: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
           TILE: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           SQUARE: tl.constexpr = False):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0., tl.float32)
    for block in range(E // K):
        k = block * K + tl.arange(0, K)
        g = block * (K // 32) + tl.arange(0, K // 32)
        a = tl.load(DY + i[:, None] * E + k[None, :])
        sa = tl.load(DYS + i[:, None] * (E // 32) + g[None, :])
        b = tl.load(WT + j[:, None] * E + k[None, :])
        sb = tl.load(WS + j[:, None] * (E // 32) + g[None, :])
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", acc)

    # The padded dW row map also aligns each dO square to its own sequence.
    # Even a completely empty block writes initialized dW operands.
    r = tl.load(ROW + i)
    valid = r >= 0
    idx = r[:, None] * W + j[None, :]
    tl.store(ZERO + idx, 0., valid[:, None])
    out = load_output(O, OS, None, r, tl.program_id(1) * N, valid, W, M, N).to(tl.float32)
    if OT is not None:
        groups = tl.program_id(0) * (M // 32) + tl.arange(0, M // 32)
        if SQUARE:
            # The stored byte and the first code of each square are already
            # valid in the transposed direction. Mask the padded groups.
            first = tl.load(ROW + groups * 32)
            codes = tl.load(OS + first[None, :] * (W // 32) + j[:, None] // 32,
                            first[None, :] >= 0, 127)
            data = tl.load(O + idx, valid[:, None], 0).to(tl.float8e4nv, bitcast=True)
        else:
            data, codes = _token_mx(out, M, N)
        store_transpose(data, codes, OT, OTS, i, j, groups, P, TILE)
    # Preserve the BF16 boundary of the linear backward in registers.
    packed, scales = _square_mx(acc.to(tl.bfloat16).to(tl.float32), M, N)
    tl.store(DO + idx, packed, valid[:, None])
    col = tl.program_id(1) * (N // 32) + tl.arange(0, N // 32)
    tl.store(DOS + r[:, None] * (W // 32) + col[None, :],
             _square_row_scales(scales, M, N), valid[:, None])
    factor = (scales.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    decoded = (packed.to(tl.float32).reshape(M // 32, 32, N // 32, 32)
               * factor[:, None, :, None]).reshape(M, N)
    heads = tl.program_id(1) * (N // D) + tl.arange(0, N // D)
    delta = tl.sum((decoded * out).reshape(M, N // D, D), 2)
    tl.store(DELTA + heads[None, :] * T + r[:, None], delta, valid[:, None])


@triton.jit
def _dw(A, AS, B, BS, PART, P: tl.constexpr, E: tl.constexpr, W: tl.constexpr,
        SPLIT: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    z = tl.program_id(2)
    acc = tl.full((M, N), 0., tl.float32)
    for block in range(z, P // K, SPLIT):
        k = block * K + tl.arange(0, K)
        g = block * (K // 32) + tl.arange(0, K // 32)
        a = tl.load(A + i[:, None] * P + k[None, :])
        b = tl.load(B + j[:, None] * P + k[None, :])
        sa = tl.load(AS + i[:, None] * (P // 32) + g[None, :])
        sb = tl.load(BS + j[:, None] * (P // 32) + g[None, :])
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", acc)
    tl.store(PART + (z * E + i[:, None]) * W + j[None, :], acc)


def projection_vjp(dy, weight, o, os, cu, square, variant, need_dw):
    """Dual-pack dY once. The dO epilogue prepares delta and the dW right operand."""
    check_output(o, os, None)
    t, _, d = o.shape
    w = 8 * d
    e = weight.size(0)
    batch = cu.numel() - 1
    if (e % 128 or not e or dy.shape != (t, e) or weight.shape != (e, w)
            or cu.dtype != torch.int32 or cu.ndim != 1 or not 1 <= batch <= 64
            or dy.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or any(x.device != o.device or not x.is_contiguous() for x in (dy, weight, cu))):
        raise ValueError("expected aligned contiguous BF16 gradients, weights and int32 query offsets")
    p = triton.cdiv(t + 32 * batch, 128) * 128
    # Bound FP32 reduction buffers independently of the token count.
    m, k, tile = ((64, 64, 64), (64, 128, 128), (32, 64, 64))[variant]
    split = min(p // 128, triton.cdiv(512, (e // tile) * (w // tile)), 16)
    rows = cu.new_empty(p)
    wrap_triton(_rows)[(p // 32,)](cu, rows, t, batch, max(2, triton.next_power_of_2(batch)))
    x = dy.new_empty((p, e), dtype=torch.float8_e4m3fn)
    xs = os.new_empty((p, e // 32))
    wt = x.new_empty((w, e))
    ws = os.new_empty((w, e // 32))
    yt = x.new_empty((e, p)) if need_dw else None
    ys = os.new_empty((e, p // 32)) if need_dw else None
    ot = x.new_empty((w, p)) if need_dw else None
    ots = os.new_empty((w, p // 32)) if need_dw else None
    wrap_triton(_dual_dy)[(p // 64, e // 128)](dy, rows, x, xs, yt, ys, p, e, 0, 64, 128, num_warps=4)
    wrap_triton(_weight)[(e // 64, w // 64)](weight, wt, ws, e, w, 64, 64, num_warps=4)
    state = (torch.empty_like(o, dtype=torch.float8_e4m3fn), torch.empty_like(os),
             o.new_empty((8, t), dtype=torch.float32), torch.empty_like(o, dtype=torch.float32))
    wrap_triton(_fused)[(p // m, w // 128)](
        x, xs, wt, ws, rows, o, os, *state, ot, ots, t, p, e, w, d, 0, m, 128, k, square,
        num_warps=2 if m == 32 else 4, num_stages=3)
    if not need_dw:
        return state, weight.new_empty(0)
    partial = dy.new_empty((split, e, w), dtype=torch.float32)
    wrap_triton(_dw)[(e // tile, w // tile, split)](
        yt, ys, ot, ots, partial, p, e, w, split, tile, tile, 128,
        num_warps=4, num_stages=3)
    return state, partial.sum(0, dtype=torch.float32).bfloat16()
