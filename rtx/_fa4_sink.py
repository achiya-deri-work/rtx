"""SM120 BF16 attention with a zero-value sink in the online softmax."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sequence(tile, CU, BATCH, LENGTH, TILES: tl.constexpr, BLOCK: tl.constexpr,
              PACKED: tl.constexpr, COMPACT: tl.constexpr):
    if COMPACT:
        lo = 0
        hi = BATCH
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            first = tl.load(CU + mid) // BLOCK + mid
            lo = tl.where(first <= tile, mid, lo)
            hi = tl.where(first <= tile, hi, mid)
        batch = lo
        block = tile - (tl.load(CU + batch) // BLOCK + batch)
    else:
        batch = tile // TILES
        block = tile % TILES
    start, length = _bounds(CU, batch, LENGTH, PACKED)
    return batch.to(tl.int64), block, start, length


@triton.jit
def _bounds(CU, batch, LENGTH, PACKED: tl.constexpr):
    if PACKED:
        start = tl.load(CU + batch).to(tl.int64)
        length = tl.load(CU + batch + 1).to(tl.int64) - start
    else:
        start = 0
        length = LENGTH
    return start, length


@triton.jit
def _load_rows(T, b, start, head, rows, length, dims, STRIDE: tl.constexpr):
    base = T + b * STRIDE[0] + head * STRIDE[2]
    offsets = (start + rows.to(tl.int64))[:, None] * STRIDE[1] + dims[None, :] * STRIDE[3]
    return tl.load(base + offsets, rows[:, None] < length, other=0)


@triton.jit
def _scores(q, k, rows, keys, nq, nk, SCALE, CAUSAL: tl.constexpr):
    scores = tl.dot(q, tl.trans(k)) * SCALE
    valid = keys[None, :] < nk
    if CAUSAL:
        valid = valid & (keys[None, :] <= rows[:, None] + nk - nq)
    return tl.where(valid, scores, -float("inf"))


@triton.jit
def _key_limit(tile, nq, nk, BM: tl.constexpr, CAUSAL: tl.constexpr):
    if CAUSAL:
        return tl.minimum(nk, tl.maximum(0, (tile + 1) * BM + nk - nq))
    return nk


@triton.jit
def _sink_masses(center, denom, sink):
    # Both tails are evaluated independently, and subtracting the maximum
    # before adding log(denom) preserves ties under a large common logit.
    has_keys = denom > 0.0
    base = tl.where(has_keys, center, 0.0)
    gap = (sink - base) - tl.log(tl.where(has_keys, denom, 1.0))
    tail = tl.exp(-tl.abs(gap))
    inv = 1.0 / (1.0 + tail)
    real = tl.where(gap <= 0, inv, tail * inv)
    virtual = tl.where(gap >= 0, inv, tail * inv)
    return tl.where(has_keys, real, 0.0), tl.where(has_keys, virtual, (sink != -float("inf")).to(tl.float32))


@triton.jit
def _sink_forward_kernel(
    Q, K, V, CU_Q, CU_K, SINK, OUT, LSE,
    SCALE, BATCH, Q_LEN, K_LEN,
    GROUP: tl.constexpr, D: tl.constexpr,
    Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    S_STRIDE: tl.constexpr, O_STRIDE: tl.constexpr, L_STRIDE: tl.constexpr,
    TILES_PER_SEQ: tl.constexpr, PACKED: tl.constexpr, COMPACT: tl.constexpr,
    HAS_SINK: tl.constexpr, CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    if COMPACT:
        # Sequence b owns tiles [floor(cu[b] / BM) + b, floor(cu[b+1] / BM) + b + 1).
        # This gives every sequence enough tiles, including misaligned prefix sums.
        lo = 0
        hi = BATCH
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            first = tl.load(CU_Q + mid) // BM + mid
            lo = tl.where(first <= tile, mid, lo)
            hi = tl.where(first <= tile, hi, mid)
        batch = lo
        tile_in_seq = tile - (tl.load(CU_Q + batch) // BM + batch)
    else:
        batch = tile // TILES_PER_SEQ
        tile_in_seq = tile % TILES_PER_SEQ

    if PACKED:
        q_start = tl.load(CU_Q + batch).to(tl.int64)
        k_start = tl.load(CU_K + batch).to(tl.int64)
        nq = tl.load(CU_Q + batch + 1).to(tl.int64) - q_start
        nk = tl.load(CU_K + batch + 1).to(tl.int64) - k_start
    else:
        q_start = 0
        k_start = 0
        nq = Q_LEN
        nk = K_LEN

    if tile_in_seq * BM >= nq:
        return

    b = batch.to(tl.int64)
    kv_head = head // GROUP
    rows = tile_in_seq * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    dims = tl.arange(0, D)
    qrows = q_start + rows.to(tl.int64)
    qptr = Q + b * Q_STRIDE[0] + qrows[:, None] * Q_STRIDE[1] + head * Q_STRIDE[2]
    q = tl.load(qptr + dims[None, :] * Q_STRIDE[3], rows[:, None] < nq, other=0)

    if HAS_SINK:
        sptr = SINK + b * S_STRIDE[0] + qrows * S_STRIDE[1] + head * S_STRIDE[2]
        row_max = tl.load(sptr, rows < nq, other=-float("inf")).to(tl.float32)
    else:
        row_max = tl.full((BM,), 0, tl.float32)
    row_sum = (row_max != -float("inf")).to(tl.float32)
    acc = tl.full((BM, D), 0, tl.float32)

    kbase = K + b * K_STRIDE[0] + k_start * K_STRIDE[1] + kv_head * K_STRIDE[2]
    vbase = V + b * V_STRIDE[0] + k_start * V_STRIDE[1] + kv_head * V_STRIDE[2]
    limit = nk
    if CAUSAL:
        limit = tl.minimum(nk, tl.maximum(0, (tile_in_seq + 1) * BM + nk - nq))

    for start in range(0, tl.cdiv(limit, BN)):
        keys = start * BN + cols
        kptr = kbase + keys[:, None].to(tl.int64) * K_STRIDE[1] + dims[None, :] * K_STRIDE[3]
        k = tl.load(kptr, keys[:, None] < nk, other=0)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        visible = keys[None, :] < nk
        if CAUSAL:
            visible = visible & (keys[None, :] <= rows[:, None] + nk - nq)
        logits = tl.where(visible, logits, -float("inf"))
        new_max = tl.maximum(row_max, tl.max(logits, axis=1))
        # A disabled sink and a fully masked tile have zero numerator and zero mass.
        center = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp(row_max - center)
        p = tl.exp(logits - center[:, None])
        row_sum = row_sum * alpha + tl.sum(p, axis=1)
        vptr = vbase + keys[:, None].to(tl.int64) * V_STRIDE[1] + dims[None, :] * V_STRIDE[3]
        v = tl.load(vptr, keys[:, None] < nk, other=0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        row_max = new_max

    divisor = tl.where(row_sum > 0.0, row_sum, 1.0)
    optr = OUT + b * O_STRIDE[0] + qrows[:, None] * O_STRIDE[1] + head * O_STRIDE[2]
    tl.store(optr + dims[None, :], acc / divisor[:, None], rows[:, None] < nq)
    lptr = LSE + b * L_STRIDE[0] + head * L_STRIDE[1] + qrows
    tl.store(lptr, row_max + tl.log(divisor), rows < nq)


def forward_with_sink(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, sink, tile=0):
    """Accept an optional per-query logit in query-row order. None means zero."""
    packed = cu_q is not None
    batch = cu_q.shape[0] - 1 if packed else q.shape[0]
    q_len, heads, d = q.shape[-3:]
    k_len, kv_heads, _ = k.shape[-3:]
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse_shape = (heads, q_len) if packed else (batch, heads, q_len)
    lse = torch.empty(lse_shape, device=q.device, dtype=torch.float32)
    if q.numel() == 0:
        return out, lse

    long = q_len >= 1024 and min(max_q or q_len, max_k or k_len) >= 256
    block_m, block_n = (64, 32) if long and d == 64 else (32, 64)
    stages = 2 if long and d == 128 else 3
    if tile:
        if tile not in (1, 2, 3):
            raise ValueError("invalid sink tile")
        block_m, block_n = {1: (32, 32), 2: (64, 32), 3: (32, 64)}[tile]
        stages = 2
    tiles_per_seq = max(1, triton.cdiv(max_q if packed and max_q is not None else q_len, block_m))
    tiles = batch * tiles_per_seq
    # With loose packed bounds, the sum of lengths limits the useful grid more tightly.
    compact_tiles = q_len // block_m + batch
    compact = packed and tiles > 2 * compact_tiles
    if compact:
        tiles = compact_tiles

    def strides(t):
        return (0, *t.stride()) if packed else tuple(t.stride())

    with torch.cuda.device(q.device):
        _sink_forward_kernel[(tiles, heads)](
            q, k, v, cu_q, cu_k, sink, out, lse, scale, batch, q_len, k_len,
            GROUP=heads // kv_heads, D=d,
            Q_STRIDE=strides(q), K_STRIDE=strides(k), V_STRIDE=strides(v),
            S_STRIDE=strides(sink) if sink is not None else (0, 0, 0),
            O_STRIDE=strides(out), L_STRIDE=strides(lse),
            TILES_PER_SEQ=tiles_per_seq, PACKED=packed, COMPACT=compact,
            HAS_SINK=sink is not None, CAUSAL=causal, BM=block_m, BN=block_n,
            num_warps=4, num_stages=stages,
        )
    return out, lse


@triton.jit
def _max_with_derivative(x, dx, y, dy):
    # A warp reduction can encounter tied scores in different operand
    # orders. A consistent derivative tie-break gives every lane one anchor.
    take_left = (x > y) | ((x == y) & (dx >= dy))
    return tl.maximum(x, y), tl.where(take_left, dx, dy)


@triton.jit
def _query_backward(
    Q, K, V, DO, CU_Q, CU_K, SINK, DLSE, STATS, DQ, DSINK,
    SCALE, BATCH, Q_LEN, K_LEN, PLANE,
    HQ: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
    QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr, DOS: tl.constexpr,
    SS: tl.constexpr, TILES: tl.constexpr, PACKED: tl.constexpr,
    COMPACT: tl.constexpr, HAS_SINK: tl.constexpr, HAS_DL: tl.constexpr,
    CAUSAL: tl.constexpr, PREP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    b, tile, qs, nq = _sequence(tl.program_id(0), CU_Q, BATCH, Q_LEN, TILES, BM, PACKED, COMPACT)
    if tile * BM >= nq:
        return
    ks, nk = _bounds(CU_K, b, K_LEN, PACKED)
    h = tl.program_id(1)
    kh = h // GROUP
    rows = tile * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    dims = tl.arange(0, D)
    q = _load_rows(Q, b, qs, h, rows, nq, dims, QS)
    do = _load_rows(DO, b, qs, h, rows, nq, dims, DOS)
    if PACKED:
        stat_row = h * Q_LEN + qs + rows.to(tl.int64)
        out_row = (qs + rows.to(tl.int64)) * HQ + h
    else:
        stat_row = (b * HQ + h) * Q_LEN + rows
        out_row = (b * Q_LEN + rows) * HQ + h
    st = STATS + stat_row
    if PREP:
        center = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.full((BM,), 0, tl.float32)
        anchor = tl.full((BM,), 0, tl.float32)
        residual = tl.full((BM,), 0, tl.float32)
    else:
        center = tl.load(st, rows < nq, other=0.)
        inv_sum = tl.load(st + PLANE, rows < nq, other=0.)
        anchor = tl.load(st + 2 * PLANE, rows < nq, other=0.)
        mean_diff = tl.load(st + 3 * PLANE, rows < nq, other=0.)
        correction = tl.load(st + 4 * PLANE, rows < nq, other=0.)
        dq = tl.full((BM, D), 0, tl.float32)

    limit = _key_limit(tile, nq, nk, BM, CAUSAL)
    for block in range(tl.cdiv(limit, BN)):
        keys = block * BN + cols
        k = _load_rows(K, b, ks, kh, keys, nk, dims, KS)
        v = _load_rows(V, b, ks, kh, keys, nk, dims, VS)
        z = _scores(q, k, rows, keys, nq, nk, SCALE, CAUSAL)
        dp = tl.dot(do, tl.trans(v))
        if PREP:
            # Keep E[dP] relative to dP of a maximum-score key. A dominant
            # key retains the contribution from rare keys even when the
            # absolute conditional mean would round to that key's dP.
            tile_max, tile_anchor = tl.reduce((z, dp), 1, _max_with_derivative)
            new_max = tl.maximum(center, tile_max)
            base = tl.where(new_max == -float("inf"), 0., new_max)
            new_anchor = tl.where(tile_max > center, tile_anchor, anchor)
            alpha = tl.exp(center - base)
            prob = tl.exp(z - base[:, None])
            residual = (residual + (anchor - new_anchor) * denom) * alpha
            residual += tl.sum(prob * (dp - new_anchor[:, None]), axis=1)
            denom = denom * alpha + tl.sum(prob, axis=1)
            anchor = new_anchor
            center = new_max
        else:
            prob = tl.exp(z - center[:, None]) * inv_sum[:, None]
            ds = prob * (((dp - anchor[:, None]) - mean_diff[:, None]) + correction[:, None])
            dq = tl.dot(ds.to(tl.bfloat16), k, dq)

    if PREP:
        if HAS_SINK:
            sp = SINK + b * SS[0] + (qs + rows.to(tl.int64)) * SS[1] + h * SS[2]
            sink = tl.load(sp, rows < nq, other=0.)
        else:
            sink = tl.full((BM,), 0., tl.float32)
        if HAS_DL:
            dlse = tl.load(DLSE + stat_row, rows < nq, other=0.)
        else:
            dlse = 0.
        real_mass, sink_mass = _sink_masses(center, denom, sink)
        inv = 1. / tl.where(denom > 0., denom, 1.)
        mean_diff = residual * inv
        mean = anchor + mean_diff
        tl.store(st, tl.where(denom > 0., center, 0.), rows < nq)
        tl.store(st + PLANE, real_mass * inv, rows < nq)
        tl.store(st + 2 * PLANE, anchor, rows < nq)
        tl.store(st + 3 * PLANE, mean_diff, rows < nq)
        tl.store(st + 4 * PLANE, sink_mass * mean + dlse, rows < nq)
        dsink = sink_mass * (dlse - real_mass * mean) if HAS_SINK else 0.
        tl.store(DSINK + out_row, dsink, rows < nq)
    else:
        tl.store(DQ + out_row[:, None] * D + dims[None, :], dq * SCALE, rows[:, None] < nq)


@triton.jit
def _key_backward(
    Q, K, V, DO, CU_Q, CU_K, STATS, DQ_ACC, DK, DV,
    SCALE, BATCH, Q_LEN, K_LEN, PLANE,
    HQ: tl.constexpr, HK: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
    QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr, DOS: tl.constexpr,
    TILES: tl.constexpr, PACKED: tl.constexpr, COMPACT: tl.constexpr,
    CAUSAL: tl.constexpr, FUSED_DQ: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    b, tile, ks, nk = _sequence(tl.program_id(0), CU_K, BATCH, K_LEN, TILES, BN, PACKED, COMPACT)
    if tile * BN >= nk:
        return
    qs, nq = _bounds(CU_Q, b, Q_LEN, PACKED)
    kh = tl.program_id(1)
    keys = tile * BN + tl.arange(0, BN)
    dims = tl.arange(0, D)
    k = _load_rows(K, b, ks, kh, keys, nk, dims, KS)
    v = _load_rows(V, b, ks, kh, keys, nk, dims, VS)
    dk = tl.full((BN, D), 0, tl.float32)
    dv = tl.full((BN, D), 0, tl.float32)
    first = 0
    if CAUSAL:
        first = tl.maximum(0, tile * BN + nq - nk) // BM
    # Each KV tile owns the full reduction over its queries and GQA
    # heads. Fixed reduction order keeps deterministic mode atomic-free.
    for part in range(GROUP):
        h = kh * GROUP + part
        for block in range(first, tl.cdiv(nq, BM)):
            rows = block * BM + tl.arange(0, BM)
            q = _load_rows(Q, b, qs, h, rows, nq, dims, QS)
            do = _load_rows(DO, b, qs, h, rows, nq, dims, DOS)
            z = _scores(q, k, rows, keys, nq, nk, SCALE, CAUSAL)
            dp = tl.dot(do, tl.trans(v))
            if PACKED:
                st = STATS + h * Q_LEN + qs + rows.to(tl.int64)
            else:
                st = STATS + (b * HQ + h) * Q_LEN + rows
            center = tl.load(st, rows < nq, other=0.)
            inv_sum = tl.load(st + PLANE, rows < nq, other=0.)
            anchor = tl.load(st + 2 * PLANE, rows < nq, other=0.)
            mean_diff = tl.load(st + 3 * PLANE, rows < nq, other=0.)
            correction = tl.load(st + 4 * PLANE, rows < nq, other=0.)
            prob = tl.exp(z - center[:, None]) * inv_sum[:, None]
            ds = prob * (((dp - anchor[:, None]) - mean_diff[:, None]) + correction[:, None])
            ds_bf16 = ds.to(tl.bfloat16)
            if FUSED_DQ:
                # Key tiles own dK/dV. Reuse their score derivatives for dQ
                # and combine contributions from different key tiles in FP32.
                if PACKED:
                    qrow = (qs + rows.to(tl.int64)) * HQ + h
                else:
                    qrow = (b * Q_LEN + rows) * HQ + h
                idx = qrow[:, None] * D + dims[None, :]
                tl.atomic_add(DQ_ACC + idx, tl.dot(ds_bf16, k), rows[:, None] < nq, sem="relaxed")
            dk = tl.dot(tl.trans(ds_bf16), q, dk)
            dv = tl.dot(tl.trans(prob.to(tl.bfloat16)), do, dv)
    if PACKED:
        out_row = (ks + keys.to(tl.int64)) * HK + kh
    else:
        out_row = (b * K_LEN + keys) * HK + kh
    index = out_row[:, None] * D + dims[None, :]
    tl.store(DK + index, dk * SCALE, keys[:, None] < nk)
    tl.store(DV + index, dv, keys[:, None] < nk)


@triton.jit
def _finish_dq(ACC, DQ, N, SCALE, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(ACC + index, index < N, other=0.)
    tl.store(DQ + index, value * SCALE, index < N)


def _tiles(length, bound, batch, block, packed):
    per_seq = max(1, triton.cdiv(bound if packed and bound is not None else length, block))
    tiles = per_seq * batch
    upper = length // block + batch
    compact = packed and tiles > 2 * upper
    return (upper if compact else tiles), per_seq, compact


def backward_with_sink(q, k, v, dout, cu_q, cu_k, max_q, max_k, causal, scale, sink, dlse=None, backward_tile=0):
    """Differentiate sink attention with centered logits and centered rowwise dP."""
    packed = cu_q is not None
    batch = cu_q.shape[0] - 1 if packed else q.shape[0]
    nq, hq, d = q.shape[-3:]
    nk, hk, _ = k.shape[-3:]
    dsink = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    dq, dk, dv = (torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))
    plane = dsink.numel()
    stats = torch.empty((5, plane), device=q.device, dtype=torch.float32)
    bound = min(max_q or nq, max_k or nk)
    long = nq >= 1024 and bound >= 256
    fused = nq >= 4096 and bound >= 512 and not torch.are_deterministic_algorithms_enabled()
    if backward_tile not in (0, 1):
        raise ValueError("invalid sink backward tile")
    qblock = 64 if long != bool(backward_tile) else 32
    kblock = 64 if fused and d == 128 else 32
    qtiles, q_per, qcompact = _tiles(nq, max_q, batch, qblock, packed)
    ktiles, k_per, kcompact = _tiles(nk, max_k, batch, kblock, packed)

    def strides(t):
        return (0, *t.stride()) if packed else tuple(t.stride())

    options = dict(HQ=hq, GROUP=hq // hk, D=d, QS=strides(q), KS=strides(k),
                   VS=strides(v), DOS=strides(dout), PACKED=packed, CAUSAL=causal)
    q_options = dict(SS=strides(sink) if sink is not None else (0, 0, 0),
                     TILES=q_per, COMPACT=qcompact, HAS_SINK=sink is not None,
                     HAS_DL=dlse is not None, BM=qblock, BN=32, num_warps=4)
    with torch.cuda.device(q.device):
        _query_backward[(qtiles, hq)](
            q, k, v, dout, cu_q, cu_k, sink, dlse, stats, dq, dsink,
            scale, batch, nq, nk, plane, PREP=True, **q_options, **options,
        )
        if fused:
            dq_acc = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
        else:
            dq_acc = None
            _query_backward[(qtiles, hq)](
                q, k, v, dout, cu_q, cu_k, sink, dlse, stats, dq, dsink,
                scale, batch, nq, nk, plane, PREP=False,
                num_stages=1 if long and d == 128 else 3, **q_options, **options,
            )
        _key_backward[(ktiles, hk)](
            q, k, v, dout, cu_q, cu_k, stats, dq_acc, dk, dv, scale, batch, nq, nk, plane,
            HK=hk, TILES=k_per, COMPACT=kcompact, FUSED_DQ=fused, BM=kblock, BN=kblock,
            num_stages=2 if fused else 3, num_warps=8 if kblock == 64 else 4, **options,
        )
        if fused:
            _finish_dq[(triton.cdiv(dq.numel(), 256),)](dq_acc, dq, dq.numel(), scale, BLOCK=256)
    return dq, dk, dv, dsink
