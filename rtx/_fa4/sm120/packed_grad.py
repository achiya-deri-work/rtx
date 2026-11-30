"""Prepare packed backward metadata and FP32 scratch, and convert completed gradients."""
import triton
import triton.language as tl


@triton.jit
def _prepare_compressed_heads(
    O, DO, LSE, DELTA, LOG2_LSE, ACCUM, CUQ,
    PADDED_ROWS: tl.constexpr, TOKENS: tl.constexpr, TILE: tl.constexpr,
    ROWS: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr, ROW_STRIDE: tl.constexpr,
):
    # Each CTA reads adjacent heads together. Visit the most recently produced O rows first.
    block = (tl.num_programs(0) - 1 - tl.program_id(0)) * ROWS
    batches = tl.arange(0, 16)
    starts = tl.load(CUQ + batches)
    padded_starts = (starts // TILE + batches) * TILE
    batch = tl.max(tl.where(padded_starts <= block, batches, 0), axis=0)
    start = tl.load(CUQ + batch)
    end = tl.load(CUQ + batch + 1)
    padded = (start // TILE + batch) * TILE
    if block < padded + tl.cdiv(end - start, TILE) * TILE:
        lanes = tl.arange(0, ROWS * HEADS)
        row = block + lanes // HEADS
        head = lanes % HEADS
        token = row - padded + start
        valid = token < end
        col = tl.arange(0, D)
        index = (token * ROW_STRIDE + head * D)[:, None] + col[None, :]
        o = tl.load(O + index, valid[:, None], 0., eviction_policy="evict_first").to(tl.float32)
        do = tl.load(DO + index, valid[:, None], 0.).to(tl.float32)
        lse = tl.load(LSE + head * TOKENS + token, valid, float("inf"))
        pos = head * PADDED_ROWS + row
        tl.store(LOG2_LSE + pos, tl.where(lse == -float("inf"), 0., lse * 1.4426950408889634))
        tl.store(DELTA + pos, tl.sum(o * do, axis=1))
        tl.store(ACCUM + pos[:, None] * D + col[None, :], 0.)


def prepare_compressed_heads(out, dout, lse, delta, log2_lse, accum, offsets, tile):
    """Prepare compressed head-major scratch from contiguous heads in each packed row."""
    heads, padded_rows = delta.shape
    rows = 16
    _prepare_compressed_heads[(triton.cdiv(padded_rows, rows),)](
        out, dout, lse, delta, log2_lse, accum, offsets,
        padded_rows, out.shape[0], tile, rows, heads, out.shape[-1], out.stride(0), num_warps=4,
    )


@triton.jit
def convert_packed_grads(
    AQ, AK, AV, DQ, DK, DV, CUQ, CUK,
    Q_STRIDE: tl.constexpr, KV_STRIDE: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, TILE_Q: tl.constexpr, TILE_K: tl.constexpr,
    SCALE, ROWS: tl.constexpr, D: tl.constexpr,
):
    row0 = tl.program_id(0) * ROWS
    group = tl.program_id(1)
    batch = tl.program_id(2)
    if group < HQ:
        head = group
        heads = HQ
        src = AQ + head * Q_STRIDE
        dst = DQ + head * D
        start = tl.load(CUQ + batch)
        end = tl.load(CUQ + batch + 1)
        padded = (start // TILE_Q + batch) * TILE_Q
        scale = SCALE
    else:
        head = (group - HQ) % HK
        heads = HK
        start = tl.load(CUK + batch)
        end = tl.load(CUK + batch + 1)
        padded = (start // TILE_K + batch) * TILE_K
        if group < HQ + HK:
            src = AK + head * KV_STRIDE
            dst = DK + head * D
            scale = SCALE
        else:
            src = AV + head * KV_STRIDE
            dst = DV + head * D
            scale = 1.0
    if row0 < end - start:
        rows = row0 + tl.arange(0, ROWS)
        cols = tl.arange(0, D)
        valid = rows[:, None] < end - start
        x = tl.load(src + (padded + rows[:, None]) * D + cols[None, :], valid, 0.0)
        tl.store(dst + (start + rows[:, None]) * heads * D + cols[None, :], x * scale, valid)


@triton.jit
def prepare_packed_grads(
    O, DO, LSE, DLSE, DELTA, LOG2_LSE, AQ, AK, AV, CUQ, CUK,
    O_ROW: tl.constexpr, O_HEAD: tl.constexpr, O_COL: tl.constexpr,
    DO_ROW: tl.constexpr, DO_HEAD: tl.constexpr, DO_COL: tl.constexpr,
    L_HEAD: tl.constexpr, L_ROW: tl.constexpr,
    DL_HEAD: tl.constexpr, DL_ROW: tl.constexpr, HAS_DL: tl.constexpr,
    STAT_HEAD: tl.constexpr, KV_HEAD: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr,
    ROWS: tl.constexpr, D: tl.constexpr,
):
    begin = tl.program_id(0) * ROWS
    head = tl.program_id(1)
    batch = tl.program_id(2)
    row = begin + tl.arange(0, ROWS)
    col = tl.arange(0, D)
    if head < HQ:
        start = tl.load(CUQ + batch)
        length = tl.load(CUQ + batch + 1) - start
        if begin < tl.cdiv(length, TM) * TM:
            token = start + row
            padded = ((start // TM + batch) * TM + row) + head * STAT_HEAD
            valid = row < length
            o = tl.load(O + token[:, None] * O_ROW + head * O_HEAD + col[None, :] * O_COL, valid[:, None], 0).to(tl.float32)
            do = tl.load(DO + token[:, None] * DO_ROW + head * DO_HEAD + col[None, :] * DO_COL, valid[:, None], 0).to(tl.float32)
            delta = tl.sum(o * do, axis=1)
            if HAS_DL:
                delta -= tl.load(DLSE + head * DL_HEAD + token * DL_ROW, valid, 0)
            lse = tl.load(LSE + head * L_HEAD + token * L_ROW, valid, float("inf"))
            tl.store(DELTA + padded, delta)
            tl.store(LOG2_LSE + padded, tl.where(lse == -float("inf"), 0., lse * 1.4426950408889634))
            tl.store(AQ + padded[:, None] * D + col[None, :], 0.)
    else:
        start = tl.load(CUK + batch)
        length = tl.load(CUK + batch + 1) - start
        if begin < tl.cdiv(length, TN) * TN:
            padded = (start // TN + batch) * TN + row
            offset = (head - HQ) * KV_HEAD + padded[:, None] * D + col[None, :]
            tl.store(AK + offset, 0.)
            tl.store(AV + offset, 0.)


@triton.jit
def order_packed_batches(CUQ, ORDER, BATCH: tl.constexpr):
    batch = tl.arange(0, BATCH)
    length = tl.load(CUQ + batch + 1) - tl.load(CUQ + batch)
    # Unique keys sort longer queries first, breaking ties in physical batch order.
    key = batch.to(tl.int64) - length.to(tl.int64) * BATCH
    sorted_keys = tl.sort(key, descending=False)
    tl.store(ORDER + batch, (sorted_keys & (BATCH - 1)).to(tl.int32))


@triton.jit
def packed_two_head_work(CUQ, CUK, WORK, GRID: tl.constexpr):
    """Emit one (batch, head, KV tile) per CTA, longest query loops first."""
    batch = tl.program_id(0)
    batches = tl.arange(0, 16)
    q_tiles = tl.cdiv(tl.load(CUQ + batches + 1) - tl.load(CUQ + batches), 32)
    k_tiles = tl.cdiv(tl.load(CUK + batches + 1) - tl.load(CUK + batches), 128)
    # At most 64 KV tiles per head under the 8192-token host bound.
    lane = tl.arange(0, 128)
    if batch < 16:
        cost = tl.sum(tl.where(batches == batch, q_tiles, 0), 0)
        earlier = (q_tiles > cost) | ((q_tiles == cost) & (batches < batch))
        first = 2 * tl.sum(tl.where(earlier, k_tiles, 0), 0)
        count = tl.sum(tl.where(batches == batch, k_tiles, 0), 0)
        head = (lane >= count).to(tl.int32)
        code = (batch << 9) | (head << 8) | (lane - head * count)
        tl.store(WORK + first + lane, code, lane < 2 * count)
    else:
        # Actual tile counts can shrink on replay. Invalidate the remaining
        # slots in the grid (at most two per packed sequence).
        first = 2 * tl.sum(k_tiles, 0)
        tl.store(WORK + first + lane, -1, first + lane < GRID)


@triton.jit
def packed_one_head_work(CUQ, CUK, WORK, GRID: tl.constexpr):
    """Emit one (batch, KV tile) per CTA, longest query loops first."""
    batch = tl.program_id(0)
    batches = tl.arange(0, 16)
    q_tiles = tl.cdiv(tl.load(CUQ + batches + 1) - tl.load(CUQ + batches), 32)
    k_tiles = tl.cdiv(tl.load(CUK + batches + 1) - tl.load(CUK + batches), 128)
    lane = tl.arange(0, 128)
    if batch < 16:
        cost = tl.sum(tl.where(batches == batch, q_tiles, 0), 0)
        earlier = (q_tiles > cost) | ((q_tiles == cost) & (batches < batch))
        first = tl.sum(tl.where(earlier, k_tiles, 0), 0)
        count = tl.sum(tl.where(batches == batch, k_tiles, 0), 0)
        # Use the shared work record layout with the head bit clear.
        code = (batch << 9) | lane
        tl.store(WORK + first + lane, code, lane < count)
    else:
        # Invalidate any slots left by the live offsets on this replay.
        first = tl.sum(k_tiles, 0)
        tl.store(WORK + first + lane, -1, first + lane < GRID)


@triton.jit
def init_causal_dq_stripes(
    counts, dq, cuq, cuk, HEADS: tl.constexpr, STRIPES: tl.constexpr,
    ROWS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr,
):
    stripe, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    tl.store(counts + (batch * HEADS + head) * STRIPES + stripe, 0)
    q_start = tl.load(cuq + batch)
    q_end = tl.load(cuq + batch + 1)
    q_len = q_end - q_start
    k_len = tl.load(cuk + batch + 1) - tl.load(cuk + batch)
    # Entirely masked stripes receive no arrival, including the empty-key case.
    if (k_len == 0) | ((stripe + 1) * ROWS <= q_len - k_len):
        first = q_start + stripe * ROWS
        end = tl.minimum(q_end, first + ROWS)
        for step in range(tl.cdiv(tl.maximum(end - first, 0) * DIM, BLOCK)):
            elem = step * BLOCK + tl.arange(0, BLOCK)
            row = first + elem // DIM
            tl.store(dq + (row * HEADS + head) * DIM + elem % DIM, 0, row < end)


@triton.jit
def init_streamed_dq_stripes(
    counts, states, dq, cuq, cuk, HEADS: tl.constexpr, STRIPES: tl.constexpr,
    CHUNKS: tl.constexpr, STRIPE_ROWS: tl.constexpr, CHUNK_ROWS: tl.constexpr,
    DIM: tl.constexpr, BLOCK: tl.constexpr,
):
    stripe, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head_slot = batch * HEADS + head
    tl.store(counts + head_slot * STRIPES + stripe, 0)
    chunks_per_stripe: tl.constexpr = STRIPE_ROWS // CHUNK_ROWS
    chunk = stripe * chunks_per_stripe + tl.arange(0, chunks_per_stripe)
    head_states = states + head_slot * (CHUNKS + 1)
    tl.store(head_states + chunk, 0, chunk < CHUNKS)
    if stripe == 0:
        # The last slot records that the head group's row statistics are ready.
        tl.store(head_states + CHUNKS, 0)

    # A sequence with no keys launches no backward CTA to retire its dQ.
    if tl.load(cuk + batch + 1) == tl.load(cuk + batch):
        first = tl.load(cuq + batch) + stripe * STRIPE_ROWS
        end = tl.minimum(tl.load(cuq + batch + 1), first + STRIPE_ROWS)
        for step in range(tl.cdiv(tl.maximum(end - first, 0) * DIM, BLOCK)):
            elem = step * BLOCK + tl.arange(0, BLOCK)
            row = first + elem // DIM
            tl.store(dq + (row * HEADS + head) * DIM + elem % DIM, 0, row < end)
