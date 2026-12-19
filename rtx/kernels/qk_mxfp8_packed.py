"""Single-replay packed attention for contiguous THD operands on SM120."""

import triton
import triton.language as tl

from .qk_mxfp8_attention import _wide
from .qk_mxfp8_ds import _score_gradients_mx, _score_operand, _square_mx, _square_row_scales
from .qk_mxfp8_output import store_output
from .qk_prologue import _amax_bits, _mxfp8_scale


@triton.jit
def packed_forward(Q, QS, K, KS, V, O, MAXIMUM, INV, CUQ, CUK, K_DESC, V_DESC,
                   HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
                   SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
                   V_MX=None, V_S=None, VM_DESC=None, CAUSAL: tl.constexpr = True, SQUARE_CODES: tl.constexpr = False,
                   STAT_STRIDE=None, DENSE_Q=None, DENSE_K=None, QB=None, QT=None, QH=None,
                   LSE=None, LONG_FIRST: tl.constexpr = False, OS=None, CORR=None,
                   SQUARE_O: tl.constexpr = False, GQ=None, GK=None):
    if LONG_FIRST:
        # Start the most expensive causal query tiles across all heads and
        # sequences first. Inactive tiles still return before touching Q/K/V.
        head, batch = tl.program_id(0), tl.program_id(1)
        tile = tl.num_programs(2) - 1 - tl.program_id(2)
    else:
        tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if CUQ is None:
        nq, nk = DENSE_Q, DENSE_K
        q0, k0 = batch * nq, batch * nk
    else:
        q0 = tl.load(CUQ + batch)
        nq = tl.load(CUQ + batch + 1) - q0
        k0 = tl.load(CUK + batch)
        nk = tl.load(CUK + batch + 1) - k0
    if tile * M >= nq:
        return
    i = tile * M + tl.arange(0, M)
    d = tl.arange(0, D)
    g = tl.arange(0, D // 32)
    qr = (q0 + i) * HEADS + head
    if GQ is not None:
        gq = tl.load(GQ + qr, i < nq, 1.).to(tl.float32)
    kv_head = head // (HEADS // KV_HEADS)
    if QS is None:
        base = batch.to(tl.int64) * QB if CUQ is None else q0.to(tl.int64) * QT
        addr = base + i.to(tl.int64) * QT + head * QH
        x = tl.load(Q + addr[:, None] + d[None, :], i[:, None] < nq, 0.)
        q, qs = _feature_mx(x.to(tl.float32), D, M)
    else:
        q = tl.load(Q + qr[:, None] * D + d[None, :], i[:, None] < nq, 0.)
        if SQUARE_CODES:
            qs = _square_row_scales(_square_codes(QS, q0 + tile * M, q0 + nq, head, HEADS, M, D), M, D)
        else:
            qs = tl.load(QS + qr[:, None] * (D // 32) + g[None, :], i[:, None] < nq, 127)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0., tl.float32)
    acc = tl.full((M, D), 0., tl.float32)
    stop = tl.maximum(0, tl.minimum(nk, (tile + 1) * M + nk - nq))
    prefix = tl.maximum(0, tl.minimum(nk, tile * M + nk - nq)) // N
    if not CAUSAL:
        stop = nk
        prefix = nk // N
    use_mx: tl.constexpr = V_MX is not None
    for stage in tl.static_range(2):
        lo = 0 if stage == 0 else prefix
        hi = prefix if stage == 0 else tl.cdiv(stop, N)
        for block in range(lo, hi):
            start = block * N
            if stage == 1 and K_DESC is not None and not use_mx:
                # End the final full-width TMA load inside this sequence.
                # Its leading overlap is excluded from the softmax below.
                start = tl.minimum(start, tl.maximum(0, nk - N))
            j = start + tl.arange(0, N)
            kr = (k0 + j) * KV_HEADS + kv_head
            mask = tl.full((N, 1), True, tl.int1) if stage == 0 else j[:, None] < nk
            if K_DESC is not None:
                k = K_DESC.load([k0 + start, kv_head * D])
            else:
                k = tl.load(K + kr[:, None] * D + d[None, :], mask, 0.)
            if SQUARE_CODES:
                ks = _square_row_scales(_square_codes(KS, k0 + start, k0 + nk, kv_head, KV_HEADS, N, D), N, D)
            else:
                ks = tl.load(KS + kr[:, None] * (D // 32) + g[None, :], mask, 127)
            if use_mx:
                if VM_DESC is None:
                    v = tl.load(V_MX + kr[:, None] * D + d[None, :], mask, 0.)
                else:
                    v = VM_DESC.load([k0 + start, kv_head * D])
                    if stage == 1:
                        v = tl.where(mask, v, 0.)
                if SQUARE_CODES:
                    vs = _square_row_scales(tl.trans(_square_codes(V_S, k0 + start, k0 + nk, kv_head, KV_HEADS, N, D)), D, N)
                else:
                    sg = start + tl.arange(0, N // 32) * 32
                    sr = (k0 + sg) * KV_HEADS + kv_head
                    vs = tl.load(V_S + sr[None, :] * (D // 32) + d[:, None] // 32,
                                 sg[None, :] < nk, 127)
            elif V_DESC is None:
                v = tl.load(V + kr[:, None] * D + d[None, :], mask, 0.)
            elif stage == 0:
                v = V_DESC.load([k0 + start, kv_head * D])
            else:
                if nk >= N:
                    v = V_DESC.load([k0 + start, kv_head * D])
                else:
                    v = tl.load(V + kr[:, None] * D + d[None, :], mask, 0.)
            s = tl.dot_scaled(q, qs, "e4m3", tl.trans(k), ks, "e4m3") * SCALE
            if GK is not None:
                gk = tl.load(GK + kr, j < nk, 1.).to(tl.float32)
                s *= gk[None, :]
            if GQ is not None:
                s *= gq[:, None]
            if stage == 1:
                visible = j[None, :] < nk
                if CAUSAL:
                    visible = visible & (j[None, :] <= i[:, None] + nk - nq)
                if K_DESC is not None and not use_mx:
                    visible &= j[None, :] >= block * N
                s = tl.where(visible, s, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(s, 1))
            center = tl.where(new_max == -float("inf"), 0., new_max)
            corr = tl.exp2((maximum - center) * 1.4426950408889634)
            p = tl.exp2((s - center[:, None]) * 1.4426950408889634)
            denom = denom * corr + tl.sum(p, 1)
            if use_mx:
                # Encode the exponentials at scale 2^-8 while summing their
                # original FP32 values for the softmax denominator.
                p_mx = (p * 256.).to(tl.float8e4nv)
                ps = tl.full((M, N // 32), 119, tl.uint8)
                acc = tl.dot_scaled(p_mx, ps, "e4m3", v, vs, "e4m3", acc * corr[:, None])
            else:
                acc = tl.dot(p.to(tl.bfloat16), v, acc * corr[:, None])
            maximum = new_max
    inv = 1. / tl.where(denom > 0., denom, 1.)
    if OS is None:
        tl.store(O + qr[:, None] * D + d[None, :], acc * inv[:, None], i[:, None] < nq)
    elif SQUARE_O:
        # An inactive query still sees keys. Exclude it from the square peak.
        values = tl.where(i[:, None] < nq, acc * inv[:, None], 0.)
        data, codes = _square_mx(values, M, D)
        tl.store(O + qr[:, None] * D + d[None, :], data, i[:, None] < nq)
        tl.store(OS + qr[:, None] * (D // 32) + g[None, :],
                 _square_row_scales(codes, M, D), i[:, None] < nq)
    elif CORR is None:
        _store_feature_mx(acc * inv[:, None], O, OS, qr, i < nq, D, M)
    else:
        store_output(O, OS, CORR, acc * inv[:, None], qr, i < nq, M, D)
    if LSE is not None:
        # ATen exposes natural-log normalization statistics even during inference.
        row = (batch * HEADS + head) * nq + i if CUQ is None else head * STAT_STRIDE + q0 + i
        tl.store(LSE + row, tl.where(denom > 0., maximum + tl.log(denom), -float("inf")), i < nq)
    if MAXIMUM is not None:
        # Paired schedules stream the same FP32 rows many times in backward.
        stat = head * STAT_STRIDE + q0 + i if STAT_STRIDE is not None else qr
        tl.store(MAXIMUM + stat, tl.where(denom > 0., maximum, 0.), i < nq)
        tl.store(INV + stat, tl.where(denom > 0., inv, 0.), i < nq)


@triton.jit
def _store_gain(X, DATA, CODES, GAIN, rows, valid, M: tl.constexpr, D: tl.constexpr):
    # Fit one multiplier per head and token to the actual stored E4M3 bytes.
    scale = (CODES.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    decoded = (DATA.to(tl.float32).reshape(M, D // 32, 32) * scale[:, :, None]).reshape(M, D)
    dot = tl.sum(X * decoded, 1)
    norm2 = tl.sum(decoded * decoded, 1)
    tl.store(GAIN + rows, tl.where(norm2 > 0., dot / norm2, 1.), valid)


@triton.jit
def pack_square_pv_value(V, DATA, SCALES, CUK, HEADS: tl.constexpr, D: tl.constexpr,
                         BLOCK: tl.constexpr, STRIDE: tl.constexpr, GAIN=None):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    k0 = tl.load(CUK + batch)
    nk = tl.load(CUK + batch + 1) - k0
    if tile * BLOCK >= nk:
        return
    k = tile * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    r = (k0 + k) * HEADS + head
    offset = r[:, None] * D + d[None, :]
    source = (k0 + k)[:, None] * STRIDE + head * D + d[None, :]
    values = tl.load(V + source, k[:, None] < nk, 0.).to(tl.float32)
    groups = values.reshape(BLOCK // 32, 32, D // 32, 32)
    abs_bits = groups.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    amax_bits = tl.max(tl.max(abs_bits, 3), 1)
    reciprocal, codes = _mxfp8_scale(amax_bits)
    encoded = (groups * reciprocal[:, None, :, None]).reshape(BLOCK, D)
    packed = encoded.to(tl.float8e4nv)
    tl.store(DATA + offset, packed, k[:, None] < nk)
    # Use the standard feature-scale addressing for dP. PV reads one code
    # per 32-token group using the same storage.
    repeated = tl.broadcast_to(codes[:, None, :], (BLOCK // 32, 32, D // 32))
    if GAIN is not None:
        _store_gain(values, packed, repeated.reshape(BLOCK, D // 32), GAIN, r, k < nk, BLOCK, D)
    g = tl.arange(0, D // 32)
    tl.store(SCALES + r[:, None] * (D // 32) + g[None, :],
             repeated.reshape(BLOCK, D // 32), k[:, None] < nk)


@triton.jit
def _feature_mx(values, D: tl.constexpr, BLOCK: tl.constexpr):
    groups = tl.reshape(values, (BLOCK, D // 32, 32))
    reciprocal, codes = _mxfp8_scale(_amax_bits(groups))
    encoded = tl.reshape(groups * reciprocal[:, :, None], (BLOCK, D))
    return encoded.to(tl.float8e4nv), codes


@triton.jit
def _store_feature_mx(values, data, scales, rows, valid, D: tl.constexpr, BLOCK: tl.constexpr):
    encoded, codes = _feature_mx(values, D, BLOCK)
    tl.store(data + rows[:, None] * D + tl.arange(0, D)[None, :], encoded, valid[:, None])
    tl.store(scales + rows[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :], codes, valid[:, None])


@triton.jit
def pack_value_gradient_operand(V, DATA, SCALES, rows, D: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(V + r[:, None] * D + tl.arange(0, D)[None, :], r[:, None] < rows, 0.)
    _store_feature_mx(values.to(tl.float32), DATA, SCALES, r, r < rows, D, BLOCK)


@triton.jit
def prepare_gradients(O, DO, DELTA, DQ, rows, D: tl.constexpr, BLOCK: tl.constexpr, DO_MX=None, DO_S=None):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = r[:, None] * D + tl.arange(0, D)[None, :]
    o = tl.load(O + offset, r[:, None] < rows, 0.).to(tl.float32)
    do = tl.load(DO + offset, r[:, None] < rows, 0.).to(tl.float32)
    tl.store(DELTA + r, tl.sum(o * do, 1), r < rows)
    if DO_MX is not None:
        _store_feature_mx(do, DO_MX, DO_S, r, r < rows, D, BLOCK)
    tl.store(DQ + offset, tl.full((BLOCK, D), 0., tl.float32), r[:, None] < rows)


@triton.jit
def _square_do_scale_row(q0, batch, block, head, HEADS: tl.constexpr):
    # Each preceding sequence gets one extra slot to cover its partial block.
    return (q0 // 32 + batch + block) * HEADS + head


@triton.jit
def prepare_token_gradients(O, DO, DELTA, DQ, CUQ, DO_DV, DO_DV_S, DO_MX, DO_S,
                            HEADS: tl.constexpr, D: tl.constexpr):
    block = tl.program_id(0)
    batch, head = tl.program_id(1) // HEADS, tl.program_id(1) % HEADS
    q0 = tl.load(CUQ + batch)
    q1 = tl.load(CUQ + batch + 1)
    if q0 + block * 32 >= q1:
        return

    token = q0 + block * 32 + tl.arange(0, 32)
    rows = token * HEADS + head
    offset = rows[:, None] * D + tl.arange(0, D)[None, :]
    valid = token < q1
    out = tl.load(O + offset, valid[:, None], 0.).to(tl.float32)
    do = tl.load(DO + offset, valid[:, None], 0.).to(tl.float32)
    tl.store(DELTA + rows, tl.sum(out * do, 1), valid)
    tl.store(DQ + offset, 0., valid[:, None])

    # One scale per 32 sequence-local tokens by 32 features. Tail tokens
    # contribute zeros to the maximum without reading the next sequence.
    encoded, scales = _square_mx(do, 32, D)
    tl.store(DO_DV + offset, encoded, valid[:, None])
    scale_row = _square_do_scale_row(q0, batch, block, head, HEADS)
    tl.store(DO_DV_S + scale_row * (D // 32) + tl.arange(0, D // 32), scales.reshape(D // 32))
    if DO_MX is not None:
        _store_feature_mx(do, DO_MX, DO_S, rows, valid, D, 32)


@triton.jit
def _dv_mx(p, do, do_scales, dv, M: tl.constexpr, N: tl.constexpr):
    # Replay P in FP32 for dS and encode normalized P only for dV.
    p_encoded = (p * 256.).to(tl.float8e4nv)
    p_scales = tl.full((N, M // 32), 119, tl.uint8)  # E8M0 code for 2**-8
    return tl.dot_scaled(p_encoded, p_scales, "e4m3", do, do_scales, "e4m3", dv)


@triton.jit
def _square_codes(ptr, first, end, head, heads: tl.constexpr, rows: tl.constexpr, d: tl.constexpr):
    # A repeated scale occupies 32 rows. Fetch just one row and derive
    # the scale fragments for both MMA orientations from those same bytes.
    pos = first + 32 * tl.arange(0, rows // 32)
    offset = (pos * heads + head) * (d // 32)
    return tl.load(ptr + offset[:, None] + tl.arange(0, d // 32)[None, :], pos[:, None] < end, 127)


@triton.jit
def packed_backward(Q, QS, K, KS, V, DO, MAXIMUM, INV, DELTA, DQ, DK, DV, CUQ, CUK,
                    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
                    SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr, BATCH: tl.constexpr,
                    UNIFORM_LEN: tl.constexpr = 0, V_S=None, DO_MX=None, DO_S=None,
                    DO_DV=None, DO_DV_S=None, DO_SQUARE: tl.constexpr = False,
                    MX_DS: tl.constexpr = False, QK_SQUARE: tl.constexpr = False, COMPACT_KV: tl.constexpr = False,
                    DIRECTIONAL: tl.constexpr = False, ALTERNATE: tl.constexpr = False,
                    REUSE_CODES: tl.constexpr = False, HALF_DQ: tl.constexpr = False, KV_SCORE: tl.constexpr = False,
                    CAUSAL: tl.constexpr = True, ENCODER: tl.constexpr = False, MAX_K: tl.constexpr = 0,
                    STAT_STRIDE=None, GROUP_SEQS: tl.constexpr = 0,
                    FLIP_DV: tl.constexpr = False, FLIP_ORDER: tl.constexpr = False,
                    LOCAL_DKV: tl.constexpr = False, DV_HEADS: tl.constexpr = 0, GQ=None, GK=None):
    worker = tl.program_id(0)
    if UNIFORM_LEN:
        # Nearby panels share the same Q, dO and dQ working set in L2.
        # At 8K the default already reverses odd panels. Schedule 3
        # instead narrows the active group to one sequence (32 MiB FP32
        # dQ for H8 D128). Keep the same panel owners and reduction dtype.
        local_8k: tl.constexpr = ALTERNATE and UNIFORM_LEN == 8192 and not HALF_DQ
        # The small causal working set fits four sequences at once. For
        # wider, longer inputs keep a single sequence's partial dQ hot.
        local_wide: tl.constexpr = ENCODER and D == 128 and (not CAUSAL or UNIFORM_LEN > 512)
        group_heads: tl.constexpr = (GROUP_SEQS if GROUP_SEQS else (1 if local_8k or local_wide else 4)) * HEADS
        tl.static_assert((BATCH * HEADS) % group_heads == 0)
        tiles: tl.constexpr = UNIFORM_LEN // N
        tile = (worker // group_heads) % tiles
        bh = (worker // (group_heads * tiles)) * group_heads + worker % group_heads
        b, h = bh // HEADS, bh % HEADS
        q0, k0 = b * UNIFORM_LEN, b * UNIFORM_LEN
        nq, nk = UNIFORM_LEN, UNIFORM_LEN
    else:
        if ENCODER:
            # Concentrate long panels on one sequence. Odd batches must
            # also use one so the final group cannot read beyond CUQ/CUK.
            group_heads: tl.constexpr = (GROUP_SEQS if GROUP_SEQS else (2 if BATCH % 2 == 0 and MAX_K <= 2048 else 1)) * HEADS
            tl.static_assert((BATCH * HEADS) % group_heads == 0)
            tiles: tl.constexpr = tl.cdiv(MAX_K, N)
            tile = (worker // group_heads) % tiles
            bh = (worker // (group_heads * tiles)) * group_heads + worker % group_heads
        elif HEADS == KV_HEADS:
            tile, bh = worker // (BATCH * HEADS), worker % (BATCH * HEADS)
        else:
            tile, bh = tl.program_id(1), worker
        b, h = bh // HEADS, bh % HEADS
        q0 = tl.load(CUQ + b)
        nq = tl.load(CUQ + b + 1) - q0
        k0 = tl.load(CUK + b)
        nk = tl.load(CUK + b + 1) - k0
        if tile * N >= nk:
            return
    kv_head = h // (HEADS // KV_HEADS)
    j = tile * N + tl.arange(0, N)
    d = tl.arange(0, D)
    g = tl.arange(0, D // 32)
    kr = (k0 + j) * KV_HEADS + kv_head
    valid_k = tl.full((N,), True, tl.int1) if UNIFORM_LEN else j < nk
    if GK is not None:
        tl.static_assert(ENCODER and MX_DS)
        gk = tl.load(GK + kr, valid_k, 1.).to(tl.float32)
    k = tl.load(K + kr[:, None] * D + d[None, :], valid_k[:, None], 0.)
    if REUSE_CODES:
        ks_tile = _square_codes(KS, k0 + tile * N, k0 + nk, kv_head, KV_HEADS, N, D)
        ks = _square_row_scales(ks_tile, N, D)
    else:
        ks = tl.load(KS + kr[:, None] * (D // 32) + g[None, :], valid_k[:, None], 127)
    v = tl.load(V + kr[:, None] * D + d[None, :], valid_k[:, None], 0.)
    if V_S is not None:
        if REUSE_CODES:
            vs_tile = _square_codes(V_S, k0 + tile * N, k0 + nk, kv_head, KV_HEADS, N, D)
            vs = _square_row_scales(vs_tile, N, D)
        else:
            vs = tl.load(V_S + kr[:, None] * (D // 32) + g[None, :], valid_k[:, None], 127)
    elif DO_MX is not None:
        # The KV owner keeps this quantized tile across its entire query loop.
        v, vs = _feature_mx(v.to(tl.float32), D, N)
    if MX_DS:
        if REUSE_CODES:
            km, kms = k, _square_row_scales(tl.trans(ks_tile), D, N)
        else:
            km, kms = _score_operand(k, ks, KS, k0 + tile * N, k0 + nk, kv_head,
                                 KV_HEADS, N, D, UNIFORM_LEN != 0, QK_SQUARE)
    else:
        kw = _wide(k, ks, N, D, UNIFORM_LEN != 0)
    dk = tl.full((N, D), 0., tl.float32)
    dv = tl.full((N, D), 0., tl.float32)
    first = tile * (N // M) if UNIFORM_LEN else tl.maximum(0, tile * N + nq - nk) // M
    if not CAUSAL:
        first = 0
    last = tl.cdiv(nq, M)
    ragged_encoder: tl.constexpr = ENCODER and UNIFORM_LEN == 0
    # Release probability fragments before dQ/dK on ragged, causal D64 and long D128 panels.
    early_dv: tl.constexpr = FLIP_DV != (ENCODER and (UNIFORM_LEN == 0 or (D == 64 and CAUSAL)
                                          or (D == 128 and UNIFORM_LEN >= 2048)))
    stagger: tl.constexpr = ENCODER and D == 128 and UNIFORM_LEN >= 4096
    for it in range(first, last):
        if FLIP_ORDER != (ALTERNATE or stagger or (UNIFORM_LEN == 8192 and MX_DS and QK_SQUARE)):
            # Neighboring KV panels visit opposite ends of the shared dQ buffer first.
            block = tl.where(tile % 2 == 0, it, last - 1 + first - it)
        else:
            block = it if HEADS == KV_HEADS else last - 1 + first - it
        i = block * M + tl.arange(0, M)
        # The loop only enters a nonempty query tile. Clamp tail reads to
        # this sequence and restore the mask before softmax and dQ stores.
        token = q0 + (tl.minimum(i, nq - 1) if ragged_encoder else i)
        qr = token * HEADS + h
        valid_q = tl.full((M,), True, tl.int1) if UNIFORM_LEN or ragged_encoder else i < nq
        q = tl.load(Q + qr[:, None] * D + d[None, :], valid_q[:, None], 0.)
        if ragged_encoder:
            # M=32. One valid row holds all codes for this query tile.
            code_row = ((q0 + block * M) * HEADS + h) * (D // 32)
            qs_tile = tl.load(QS + code_row + g[None, :])
            qs = _square_row_scales(qs_tile, M, D)
        elif REUSE_CODES:
            qs_tile = _square_codes(QS, q0 + block * M, q0 + nq, h, HEADS, M, D)
            qs = _square_row_scales(qs_tile, M, D)
        else:
            qs = tl.load(QS + qr[:, None] * (D // 32) + g[None, :], valid_q[:, None], 127)
        if DO is not None:
            do = tl.load(DO + qr[:, None] * D + d[None, :], valid_q[:, None], 0.)
        if DO_MX is not None:
            do_mx = tl.load(DO_MX + qr[:, None] * D + d[None, :], valid_q[:, None], 0.)
            if ragged_encoder:
                dos_tile = tl.load(DO_S + code_row + g[None, :])
                dos = _square_row_scales(dos_tile, M, D)
            elif REUSE_CODES:
                dos_tile = _square_codes(DO_S, q0 + block * M, q0 + nq, h, HEADS, M, D)
                dos = _square_row_scales(dos_tile, M, D)
            else:
                dos = tl.load(DO_S + qr[:, None] * (D // 32) + g[None, :], valid_q[:, None], 127)
        if DO_DV is not None:
            if DO_SQUARE and DO_MX is not None:
                do_dv = do_mx
            else:
                do_dv = tl.load(DO_DV + qr[:, None] * D + d[None, :], valid_q[:, None], 0.)
            if REUSE_CODES:
                do_dv_scales = _square_row_scales(tl.trans(dos_tile), D, M)
            else:
                groups = tl.arange(0, M // 32)
                first_query = block * M + groups * 32
                if DO_SQUARE:
                    scale_row = (q0 + first_query) * HEADS + h
                else:
                    scale_row = _square_do_scale_row(q0, b, block * (M // 32) + groups, h, HEADS)
                do_dv_scales = tl.load(DO_DV_S + scale_row[None, :] * (D // 32) + d[:, None] // 32,
                                       first_query[None, :] < nq, 127)
        stat = h * STAT_STRIDE + token if STAT_STRIDE is not None else qr
        maximum = tl.load(MAXIMUM + stat, valid_q, 0.)
        inv = tl.load(INV + stat, valid_q, 0.)
        delta = tl.load(DELTA + stat, valid_q, 0.)
        if ragged_encoder:
            valid_q = i < nq
        visible = valid_q[:, None] & valid_k[None, :]
        if CAUSAL:
            visible = visible & (j[None, :] <= i[:, None] + (nk - nq))
        if HEADS == KV_HEADS and not KV_SCORE:
            s = tl.dot_scaled(q, qs, "e4m3", tl.trans(k), ks, "e4m3") * SCALE
            p = tl.exp(tl.where(visible, s - maximum[:, None], -float("inf"))) * inv[:, None]
            if DO_MX is None:
                dp = tl.dot(do, tl.trans(v))
            else:
                dp = tl.dot_scaled(do_mx, dos, "e4m3", tl.trans(v), vs, "e4m3")
            ds = p * (dp - delta[:, None])
            if MX_DS:
                if REUSE_CODES:
                    qm, qms = q, _square_row_scales(tl.trans(qs_tile), D, M)
                else:
                    qm, qms = _score_operand(q, qs, QS, q0 + block * M, q0 + nq, h,
                                         HEADS, M, D, UNIFORM_LEN != 0, QK_SQUARE)
                dq, dk = _score_gradients_mx(ds, qm, qms, km, kms, dk, M, N, DIRECTIONAL)
            else:
                ds = ds.to(tl.bfloat16)
                dk = tl.dot(tl.trans(ds), _wide(q, qs, M, D, UNIFORM_LEN != 0), dk)
            if DO_DV is None:
                dv = tl.dot(tl.trans(p.to(tl.bfloat16)), do, dv)
            else:
                dv = _dv_mx(tl.trans(p), do_dv, do_dv_scales, dv, M, N)
            if not MX_DS:
                dq = tl.dot(ds, kw)
        else:
            # KV-by-query score fragments feed both local gradient products directly.
            s = tl.dot_scaled(k, ks, "e4m3", tl.trans(q), qs, "e4m3") * SCALE
            if GK is not None:
                s *= gk[:, None]
            if GQ is not None:
                gq = tl.load(GQ + qr, valid_q, 1.).to(tl.float32)
                s *= gq[None, :]
            p = tl.exp(tl.where(tl.trans(visible), s - maximum[None, :], -float("inf"))) * inv[None, :]
            if DO_MX is None:
                dp = tl.dot(v, tl.trans(do))
            else:
                dp = tl.dot_scaled(v, vs, "e4m3", tl.trans(do_mx), dos, "e4m3")
            ds = p * (dp - delta[None, :])
            # Treat the fitted gains as constants. Apply their product once
            # before the shared dS round used for dQ and dK. dV uses p alone.
            if GK is not None:
                ds *= gk[:, None]
            if GQ is not None:
                ds *= gq[None, :]
            if MX_DS:
                if REUSE_CODES:
                    qm, qms = q, _square_row_scales(tl.trans(qs_tile), D, M)
                else:
                    qm, qms = _score_operand(q, qs, QS, q0 + block * M, q0 + nq, h,
                                         HEADS, M, D, UNIFORM_LEN != 0, QK_SQUARE)
                if ENCODER:
                    # KV-major scores give each warp a complete 32x32 square.
                    # Reduce each square once, preserving the original E8M0 rule.
                    tl.static_assert(M == 32 and N == 64)
                    groups = ds.reshape(N // 32, 32 * M)
                    maxima = tl.max(groups.to(tl.uint32, bitcast=True) & 0x7FFFFFFF, 1)
                    reciprocal, codes = _mxfp8_scale(maxima)
                    codes = tl.where(maxima == 0, 127, codes).to(tl.uint8)
                    ds8 = (groups * reciprocal[:, None]).reshape(N, M).to(tl.float8e4nv)
                    if early_dv or LOCAL_DKV:
                        dv = _dv_mx(p, do_dv, do_dv_scales, dv, M, N)
                    # Retire both local products before constructing the
                    # transposed dQ fragment for the FP32 atomic update.
                    if LOCAL_DKV:
                        dk = tl.dot_scaled(ds8, _square_row_scales(codes[:, None], N, M),
                                           "e4m3", qm, qms, "e4m3", acc=dk)
                    dq = tl.dot_scaled(tl.trans(ds8), _square_row_scales(codes[None, :], M, N),
                                       "e4m3", km, kms, "e4m3")
                    if not LOCAL_DKV:
                        dk = tl.dot_scaled(ds8, _square_row_scales(codes[:, None], N, M),
                                           "e4m3", qm, qms, "e4m3", acc=dk)
                else:
                    dq, dk = _score_gradients_mx(tl.trans(ds), qm, qms, km, kms, dk, M, N, DIRECTIONAL)
            else:
                ds = ds.to(tl.bfloat16)
                dk = tl.dot(ds, _wide(q, qs, M, D, UNIFORM_LEN != 0), dk)
            if DO_DV is None:
                dv = tl.dot(p.to(tl.bfloat16), do, dv)
            elif not early_dv and not LOCAL_DKV:
                dv = _dv_mx(p, do_dv, do_dv_scales, dv, M, N)
            if not MX_DS:
                dq = tl.dot(tl.trans(ds), kw)
        if HALF_DQ:
            # Diagnostic only. Fixed 2**9 scaling can overflow on high-gain heads.
            part = (dq * (SCALE * 512.)).to(tl.float16)
            tl.atomic_add(DQ + qr[:, None] * D + d[None, :], part, valid_q[:, None], sem="relaxed")
        else:
            tl.atomic_add(DQ + qr[:, None] * D + d[None, :], dq * SCALE, valid_q[:, None], sem="relaxed")
    if COMPACT_KV:
        offset = kr[:, None] * D + d[None, :]
        tl.atomic_add(DK + offset, dk * SCALE, valid_k[:, None], sem="relaxed")
        tl.atomic_add(DV + offset, dv, valid_k[:, None], sem="relaxed")
    else:
        row = (k0 + j) * HEADS + h
        # GQA still writes FP32 partials. Only the final BF16 store is strided.
        if DV_HEADS:
            tl.static_assert(HEADS == KV_HEADS)
            v_row = (k0 + j) * DV_HEADS + (DV_HEADS - HEADS) + h
        else:
            v_row = row
        if DK is None:
            tl.static_assert(DV_HEADS >= 2 * HEADS)
            tl.store(DV + (v_row - HEADS)[:, None] * D + d[None, :], dk * SCALE, valid_k[:, None])
        else:
            tl.store(DK + row[:, None] * D + d[None, :], dk * SCALE, valid_k[:, None])
        tl.store(DV + v_row[:, None] * D + d[None, :], dv, valid_k[:, None])


@triton.jit
def reduce_kv(DK, DV, K, V, rows, GROUP: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
              DV_HEADS: tl.constexpr = 0):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    offset = r[:, None] * GROUP * D + d[None, :]
    dk = tl.full((BLOCK, D), 0., tl.float32)
    dv = tl.full((BLOCK, D), 0., tl.float32)
    for h in tl.static_range(GROUP):
        dk += tl.load(DK + offset + h * D, r[:, None] < rows, 0.)
        dv += tl.load(DV + offset + h * D, r[:, None] < rows, 0.)
    if DV_HEADS:
        # The grouped panel contract is 8 Q and 2 KV heads per token.
        v_row = (r // 2) * DV_HEADS + (DV_HEADS - 2) + r % 2
    else:
        v_row = r
    if K is None:
        tl.static_assert(DV_HEADS >= 4)
        tl.store(V + (v_row - 2)[:, None] * D + d[None, :], dk, r[:, None] < rows)
    else:
        tl.store(K + r[:, None] * D + d[None, :], dk, r[:, None] < rows)
    tl.store(V + v_row[:, None] * D + d[None, :], dv, r[:, None] < rows)


@triton.jit
def matched_delta(Q, QS, K, KS, V, VS, DO, DOS, MAXIMUM, INV, CUQ, CUK, DELTA,
                  H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                  M: tl.constexpr, N: tl.constexpr):
    """Query-owned linear-storage reference pass for the all-MX causal recipe."""
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    q0, k0 = tl.load(CUQ + batch), tl.load(CUK + batch)
    nq, nk = tl.load(CUQ + batch + 1) - q0, tl.load(CUK + batch + 1) - k0
    if tile * M >= nq:
        return
    i, d, g = tile * M + tl.arange(0, M), tl.arange(0, D), tl.arange(0, D // 32)
    r = (q0 + i) * H + head
    u = r[:, None] * D + d[None, :]
    us = r[:, None] * (D // 32) + g[None, :]
    q = tl.load(Q + u, i[:, None] < nq, 0.)
    qs = tl.load(QS + us, i[:, None] < nq, 127)
    do = tl.load(DO + u, i[:, None] < nq, 0.)
    dos = tl.load(DOS + us, i[:, None] < nq, 127)
    center = tl.load(MAXIMUM + r, i < nq, 0.)
    inv = tl.load(INV + r, i < nq, 0.)
    delta = tl.full((M,), 0., tl.float32)
    stop = tl.maximum(0, tl.minimum(nk, (tile + 1) * M + nk - nq))
    for block in range(0, tl.cdiv(stop, N)):
        j = block * N + tl.arange(0, N)
        row = (k0 + j) * HK + head // (H // HK)
        idx = row[:, None] * D + d[None, :]
        sid = row[:, None] * (D // 32) + g[None, :]
        k = tl.load(K + idx, j[:, None] < nk, 0.)
        ks = tl.load(KS + sid, j[:, None] < nk, 127)
        v = tl.load(V + idx, j[:, None] < nk, 0.)
        vs = tl.load(VS + sid, j[:, None] < nk, 127)
        scores = tl.dot_scaled(q, qs, "e4m3", tl.trans(k), ks, "e4m3") * SCALE
        dp = tl.dot_scaled(do, dos, "e4m3", tl.trans(v), vs, "e4m3")
        valid = (i[:, None] < nq) & (j[None, :] < nk) & (j[None, :] <= i[:, None] + nk - nq)
        p = tl.exp(tl.where(valid, scores - center[:, None], -float("inf"))) * inv[:, None]
        delta += tl.sum(p * dp, 1)
    tl.store(DELTA + r, delta, i < nq)

@triton.jit
def restore_half_dq(SRC, DST, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(SRC + i, i < size, 0.).to(tl.float32)
    tl.store(DST + i, x * (1. / 512.), i < size)
