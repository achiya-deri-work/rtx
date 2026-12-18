"""Block32 expert backward with retained gate/up and exact forward products."""
import torch
import triton
import triton.language as tl

from .mxfp8_saved_dw import _decode_rows, _store_transposed


@triton.jit
def _store_rows(X, P, S, row, col, WIDTH: tl.constexpr):
    peaks = tl.max(tl.abs(X).to(tl.int32, bitcast=True), 1)
    exp = (peaks >> 23) - 8 + ((peaks & 0x7fffff) > 0x600000).to(tl.int32)
    code = tl.where(peaks > 0x7f800000, 255, tl.maximum(0, exp))
    inv = ((254 - tl.maximum(1, code)) << 23).to(tl.float32, bitcast=True)
    inv = tl.where(code == 255, 0., inv)
    tl.store(P + row[:, None] * WIDTH + col[None, :], (X * inv[:, None]).to(tl.float8e4nv))
    tl.store(S + row * (WIDTH // 32) + tl.program_id(0), code.to(tl.uint8))


@triton.jit
def _prepare(X, DY, IDS, INVERSE, W, INDEX, Y, SY, YT, SYT, XT, SXT,
             N: tl.constexpr, D: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
             M: tl.constexpr, INDEXED: tl.constexpr, ROWS: tl.constexpr):
    expert = tl.program_id(2)
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(0) * 32 + tl.arange(0, 32)
    slot = expert * C + row
    token = tl.load(IDS + slot, row < C, -1).to(tl.int32)
    valid = (token >= 0) & (token < N)
    found = tl.full((ROWS,), False, tl.int1)
    for j in tl.static_range(K):
        found |= tl.load(INVERSE + token * K + j, valid, -1) == slot
    if tl.program_id(0) == 0:
        tl.store(INDEX + expert * M + row, tl.where(found, token, -1))
    weight = tl.load(W + slot, found, 0.)
    idx = token[:, None] * D + col[None, :]
    dy = tl.load(DY + idx, found[:, None], 0.)
    y = (dy * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    base = expert * M * D
    _store_rows(y, Y + base, SY + base // 32, row, col, D)
    _store_transposed(y, YT + base, SYT + base // 32, row, col, M, False, ROWS, 32)
    if not INDEXED:
        x = tl.load(X + idx, found[:, None], 0.).to(tl.float32)
        _store_transposed(x, XT + base, SXT + base // 32, row, col, M, False, ROWS, 32)


@triton.jit
def _derivative(DH, GU, SGU, P, S, DP, SDP, DPT, SDPT, PT, SPT,
                M: tl.constexpr, H: tl.constexpr, PACKED: tl.constexpr, ROWS: tl.constexpr):
    expert = tl.program_id(2)
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(0) * 32 + tl.arange(0, 32)
    base = expert * M * H
    idx = (expert * M + row[:, None]) * H + col[None, :]
    gu = (expert * M + row[:, None]) * (2 * H) + col[None, :]
    if PACKED:
        gate = _decode_rows(GU, SGU, gu)
        up = _decode_rows(GU, SGU, gu + H)
    else:
        gate = tl.load(GU + gu).to(tl.float32)
        up = tl.load(GU + gu + H).to(tl.float32)
    dh = tl.load(DH + idx).to(tl.float32)
    sig = 1. / (1. + tl.exp(-gate))
    for plane in tl.static_range(2):
        if plane == 0:
            value = dh * up * sig * (1. + gate * (1. - sig))
        else:
            value = dh * (gate * sig)
        v = value.to(tl.bfloat16).to(tl.float32)
        # dX consumes [token, gate/up, H], dW consumes [gate/up, H, token].
        _store_rows(v, DP + 2 * base, SDP + 2 * base // 32, 2 * row + plane, col, H)
        dest = (2 * expert + plane) * M * H
        _store_transposed(v, DPT + dest, SDPT + dest // 32, row, col, M, False, ROWS, 32)
    hidden = _decode_rows(P, S, idx)
    _store_transposed(hidden, PT + base, SPT + base // 32, row, col, M, False, ROWS, 32)


def compile_prepare(n, d, e, c, k, capacity, indexed):
    rows = 64 if capacity % 64 == 0 else 32
    grid = (d // 32, capacity // rows, e)

    def launch(x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt):
        with torch.cuda.device(x.device):
            _prepare[grid](x, dy, ids, inverse, weights, index, y, sy, yt, syt, xt, sxt,
                           n, d, c, k, capacity, indexed, rows, num_warps=4)
    return launch


def compile_derivative(e, capacity, h, packed):
    rows = 64 if capacity % 64 == 0 else 32
    grid = (h // 32, capacity // rows, e)

    def launch(dh, gu, sgu, p, s, dp, sdp, dpt, sdpt, pt, spt):
        with torch.cuda.device(dh.device):
            _derivative[grid](dh, gu, sgu, p, s, dp, sdp, dpt, sdpt, pt, spt,
                              capacity, h, packed, rows, num_warps=4)
    return launch
