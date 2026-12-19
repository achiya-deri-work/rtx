"""Online SM120 attention. Only QK and its replay use block-scaled MMA."""

import triton
import triton.language as tl


@triton.jit
def _segment(CU, batch, MAX_LEN):
    if CU is None:
        return 0, MAX_LEN
    else:
        start = tl.load(CU + batch).to(tl.int64)
        return start, tl.load(CU + batch + 1) - start


@triton.jit
def _head(T, batch, start, head, S):
    return T + batch.to(tl.int64) * S[0] + start * S[1] + head.to(tl.int64) * S[2]


@triton.jit
def _load_rows(T, rows, width, length, S, OTHER: tl.constexpr = 0.):
    offsets = rows.to(tl.int64)[:, None] * S[1] + width[None, :] * S[3]
    return tl.load(T + offsets, rows[:, None] < length, other=OTHER)


@triton.jit
def _store_rows(T, rows, width, length, values, S):
    offsets = rows.to(tl.int64)[:, None] * S[1] + width[None, :] * S[3]
    tl.store(T + offsets, values, rows[:, None] < length)


@triton.jit
def _scores(q, qs, k, ks, qi, ki, nq, nk, alpha, CAUSAL: tl.constexpr):
    scores = tl.dot_scaled(q, qs, "e4m3", tl.trans(k), ks, "e4m3") * alpha
    visible = (qi[:, None] < nq) & (ki[None, :] < nk)
    if CAUSAL:
        visible &= ki[None, :] <= qi[:, None] + (nk - nq)
    return tl.where(visible, scores, -float("inf"))


@triton.jit
def _replay(q, qs, k, ks, i, j, nq, nk, alpha, CAUSAL: tl.constexpr, do, v, maximum, inv, delta):
    s = _scores(q, qs, k, ks, i, j, nq, nk, alpha, CAUSAL)
    p = tl.exp(s - maximum[:, None]) * inv[:, None]
    dp = tl.dot(do, tl.trans(v))
    return p, (p * (dp - delta[:, None])).to(tl.bfloat16)


@triton.jit
def _wide(data, scales, ROWS: tl.constexpr, D: tl.constexpr, DIRECT_EXPONENT: tl.constexpr = False):
    # The two score-gradient products contract tokens. Feature-axis MX scales
    # are valid for reconstructing these local operands, not for those MMAs.
    if DIRECT_EXPONENT:
        # E8M0 and BF16 have the same exponent bias. Code zero denotes 2^-127,
        # a BF16 subnormal, and 255 denotes NaN.
        bits = scales.to(tl.uint16) << 7
        bits = tl.where(scales == 0, 0x0040, tl.where(scales == 255, 0x7fc0, bits))
        scale = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        values = data.to(tl.bfloat16).to(tl.float32)
    else:
        scale = tl.exp2(scales.to(tl.float32) - 127.)
        scale = tl.where(scales == 255, float("nan"), scale)
        values = data.to(tl.float32)
    blocks = tl.reshape(values, (ROWS, D // 32, 32))
    return tl.reshape(blocks * scale[:, :, None], (ROWS, D)).to(tl.bfloat16)


@triton.jit
def _forward(Q, QS, K, KS, V, O, MAXIMUM, INV_SUM, CUQ, CUK, alpha,
             sq_b, sq_t, sq_h, sq_d, sqs_b, sqs_t, sqs_h, sqs_d,
             sk_b, sk_t, sk_h, sk_d, sks_b, sks_t, sks_h, sks_d,
             sv_b, sv_t, sv_h, sv_d, so_b, so_t, so_h, so_d,
             GROUP: tl.constexpr, D: tl.constexpr,
             MAX_Q, MAX_K, CAUSAL: tl.constexpr,
             M: tl.constexpr, N: tl.constexpr):
    SQ = (sq_b, sq_t, sq_h, sq_d)
    SQS = (sqs_b, sqs_t, sqs_h, sqs_d)
    SK = (sk_b, sk_t, sk_h, sk_d)
    SKS = (sks_b, sks_t, sks_h, sks_d)
    SV = (sv_b, sv_t, sv_h, sv_d)
    SO = (so_b, so_t, so_h, so_d)
    tile, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    alpha = tl.cast(alpha, tl.float32)
    q0, nq = _segment(CUQ, b, MAX_Q)
    k0, nk = _segment(CUK, b, MAX_K)
    if tile * M >= nq:
        return
    i = tile * M + tl.arange(0, M)
    d = tl.arange(0, D)
    g = tl.arange(0, D // 32)
    q = _load_rows(_head(Q, b, q0, h, SQ), i, d, nq, SQ)
    qs = _load_rows(_head(QS, b, q0, h, SQS), i, g, nq, SQS, 127)
    kptr = _head(K, b, k0, h // GROUP, SK)
    ksptr = _head(KS, b, k0, h // GROUP, SKS)
    vptr = _head(V, b, k0, h // GROUP, SV)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0., tl.float32)
    acc = tl.full((M, D), 0., tl.float32)
    stop = nk
    if CAUSAL:
        stop = tl.maximum(0, tl.minimum(nk, (tile + 1) * M + nk - nq))
    for block in range(tl.cdiv(stop, N)):
        j = block * N + tl.arange(0, N)
        k = _load_rows(kptr, j, d, nk, SK)
        ks = _load_rows(ksptr, j, g, nk, SKS, 127)
        s = _scores(q, qs, k, ks, i, j, nq, nk, alpha, CAUSAL)
        new_max = tl.maximum(maximum, tl.max(s, axis=1))
        center = tl.where(new_max == -float("inf"), 0., new_max)
        correction = tl.exp(maximum - center)
        p = tl.exp(s - center[:, None])
        denom = denom * correction + tl.sum(p, axis=1)
        v = _load_rows(vptr, j, d, nk, SV)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * correction[:, None])
        maximum = new_max

    inv = 1. / tl.where(denom > 0., denom, 1.)
    _store_rows(_head(O, b, q0, h, SO), i, d, nq, acc * inv[:, None], SO)
    if MAXIMUM is not None:
        # Stats are contiguous [..., token, head] in the output's logical order.
        row = (b.to(tl.int64) * SO[0] + (q0 + i.to(tl.int64)) * SO[1]) // D + h
        tl.store(MAXIMUM + row, tl.where(denom > 0., maximum, 0.), i < nq)
        tl.store(INV_SUM + row, tl.where(denom > 0., inv, 0.), i < nq)


@triton.jit
def _backward(Q, QS, K, KS, V, DO, MAXIMUM, INV_SUM, DELTA, DQ, DK, DV, CUQ, CUK, alpha,
              sq_b, sq_t, sq_h, sq_d, sqs_b, sqs_t, sqs_h, sqs_d,
             sk_b, sk_t, sk_h, sk_d, sks_b, sks_t, sks_h, sks_d,
             sv_b, sv_t, sv_h, sv_d, sdo_b, sdo_t, sdo_h, sdo_d,
             sdq_b, sdq_t, sdq_h, sdq_d, sdk_b, sdk_t, sdk_h, sdk_d,
             GROUP: tl.constexpr, D: tl.constexpr, MAX_Q, MAX_K,
              CAUSAL: tl.constexpr, QUERY_OWNER: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
              INTERLEAVE: tl.constexpr = False):
    SQ = (sq_b, sq_t, sq_h, sq_d)
    SQS = (sqs_b, sqs_t, sqs_h, sqs_d)
    SK = (sk_b, sk_t, sk_h, sk_d)
    SKS = (sks_b, sks_t, sks_h, sks_d)
    SV = (sv_b, sv_t, sv_h, sv_d)
    SDO = (sdo_b, sdo_t, sdo_h, sdo_d)
    SDQ = (sdq_b, sdq_t, sdq_h, sdq_d)
    SDK = (sdk_b, sdk_t, sdk_h, sdk_d)
    if INTERLEAVE:
        # Visit all heads and sequences at a given tile before advancing.
        tile, owner_head, b = tl.program_id(2), tl.program_id(0), tl.program_id(1)
    else:
        tile, owner_head, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    alpha = tl.cast(alpha, tl.float32)
    q0, nq = _segment(CUQ, b, MAX_Q)
    k0, nk = _segment(CUK, b, MAX_K)
    d = tl.arange(0, D)
    g = tl.arange(0, D // 32)
    if QUERY_OWNER:
        if INTERLEAVE:
            # Last causal queries and first keys own the longest loops.
            tile = tl.cdiv(nq, M) - 1 - tile
            if tile < 0:
                return
        if tile * M >= nq:
            return
        i = tile * M + tl.arange(0, M)
        kv_head = owner_head // GROUP
        q = _load_rows(_head(Q, b, q0, owner_head, SQ), i, d, nq, SQ)
        qs = _load_rows(_head(QS, b, q0, owner_head, SQS), i, g, nq, SQS, 127)
        do = _load_rows(_head(DO, b, q0, owner_head, SDO), i, d, nq, SDO)
        row = (b.to(tl.int64) * SDQ[0] + (q0 + i.to(tl.int64)) * SDQ[1]) // D + owner_head
        maximum = tl.load(MAXIMUM + row, i < nq, 0.)
        inv = tl.load(INV_SUM + row, i < nq, 0.)
        delta = tl.load(DELTA + row, i < nq, 0.)
        dq = tl.full((M, D), 0., tl.float32)
        stop = nk
        if CAUSAL:
            stop = tl.maximum(0, tl.minimum(nk, (tile + 1) * M + nk - nq))
        for block in range(tl.cdiv(stop, N)):
            j = block * N + tl.arange(0, N)
            k = _load_rows(_head(K, b, k0, kv_head, SK), j, d, nk, SK)
            ks = _load_rows(_head(KS, b, k0, kv_head, SKS), j, g, nk, SKS, 127)
            v = _load_rows(_head(V, b, k0, kv_head, SV), j, d, nk, SV)
            p, ds = _replay(q, qs, k, ks, i, j, nq, nk, alpha, CAUSAL, do, v, maximum, inv, delta)
            dq = tl.dot(ds, _wide(k, ks, N, D), dq)
        _store_rows(_head(DQ, b, q0, owner_head, SDQ), i, d, nq, dq * alpha, SDQ)
    else:
        if tile * N >= nk:
            return
        j = tile * N + tl.arange(0, N)
        k = _load_rows(_head(K, b, k0, owner_head, SK), j, d, nk, SK)
        ks = _load_rows(_head(KS, b, k0, owner_head, SKS), j, g, nk, SKS, 127)
        v = _load_rows(_head(V, b, k0, owner_head, SV), j, d, nk, SV)
        dk = tl.full((N, D), 0., tl.float32)
        dv = tl.full((N, D), 0., tl.float32)
        first = 0
        if CAUSAL:
            first = tl.maximum(0, tile * N + nq - nk) // M
        for head_offset in range(GROUP):
            h = owner_head * GROUP + head_offset
            for block in range(first, tl.cdiv(nq, M)):
                i = block * M + tl.arange(0, M)
                q = _load_rows(_head(Q, b, q0, h, SQ), i, d, nq, SQ)
                qs = _load_rows(_head(QS, b, q0, h, SQS), i, g, nq, SQS, 127)
                do = _load_rows(_head(DO, b, q0, h, SDO), i, d, nq, SDO)
                row = (b.to(tl.int64) * SDQ[0] + (q0 + i.to(tl.int64)) * SDQ[1]) // D + h
                maximum = tl.load(MAXIMUM + row, i < nq, 0.)
                inv = tl.load(INV_SUM + row, i < nq, 0.)
                delta = tl.load(DELTA + row, i < nq, 0.)
                p, ds = _replay(q, qs, k, ks, i, j, nq, nk, alpha, CAUSAL, do, v, maximum, inv, delta)
                dk = tl.dot(tl.trans(ds), _wide(q, qs, M, D), dk)
                dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
        _store_rows(_head(DK, b, k0, owner_head, SDK), j, d, nk, dk * alpha, SDK)
        _store_rows(_head(DV, b, k0, owner_head, SDK), j, d, nk, dv, SDK)
