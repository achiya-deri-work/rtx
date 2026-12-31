"""Schedule IDs shared by the projected kernels, autograd and offline tuner."""

from typing import NamedTuple

SCHEDULES = ("baseline", "reuse", "reuse_three_stages", "reuse_alternate",
             "kv_scores", "wide_dq", "wide_dq_zero", "encoder_mha64", "square_panels")

ENCODER = 7
PANELS = 8
PAIRED = (ENCODER, PANELS)
FUSED_ZERO = (6, *PAIRED)
WIDE_DQ = (5, *FUSED_ZERO)


QUERY_HEADS = (4, 8, 12, 16, 24, 32)


def supports_cute(heads, kv_heads, width, batch, bound, tokens):
    return (heads in QUERY_HEADS and kv_heads > 0 and heads % kv_heads == 0
            and width in (64, 128) and 1 <= batch <= 256 and 1 <= bound <= 8192
            and 0 < tokens <= batch * bound and tokens * heads * width < 2**31)


def supports_panels(heads, kv_heads, width, batch, bound, tokens):
    """Only scalar metadata. Offsets stay on device and may change on replay."""
    return (heads == 8 and kv_heads in (2, 8) and width in (64, 128)
            and 1 <= batch <= 64 and 1 <= bound <= 8192 and 0 < tokens <= batch * bound)


# Only the integer index crosses autograd and the dispatcher. Entries change
# scheduling within PANELS, never its FP32 dQ or square-scale contract.
class PanelPlan(NamedTuple):
    name: str
    offsets: bool = False
    group: int = 0
    flip_dv: bool = False
    flip_order: bool = False
    rows: int = 0
    stages: int = 0
    partial_kv: bool = False
    long_first: bool = False
    local_dkv: bool = False
    combined: bool = False
    restore_o: bool = False
    projection_tile: int = 0
    cute: bool = False


PLANS = (
    PanelPlan("default"),
    PanelPlan("offsets", offsets=True),
    PanelPlan("single", group=1),
    PanelPlan("pair", group=2),
    PanelPlan("dv_order", flip_dv=True),
    PanelPlan("traversal", flip_order=True),
    PanelPlan("small_query", rows=64),
    PanelPlan("large_query", rows=128),
    PanelPlan("three_stages", stages=3),
    PanelPlan("partial_kv", partial_kv=True),
    PanelPlan("quad", group=4),
    PanelPlan("long_first", long_first=True),
    PanelPlan("local_dkv", local_dkv=True),
    PanelPlan("combined_qkv", combined=True),
    PanelPlan("restore_o", restore_o=True),
    PanelPlan("combined_restore_o", combined=True, restore_o=True),
    PanelPlan("mx_wide", projection_tile=1),
    PanelPlan("mx_short", projection_tile=2),
    PanelPlan("combined_mx_wide", combined=True, projection_tile=1),
    PanelPlan("combined_mx_short", combined=True, projection_tile=2),
    PanelPlan("combined_local_dkv", combined=True, local_dkv=True),
    PanelPlan("restore_local_dkv", restore_o=True, local_dkv=True),
    PanelPlan("combined_restore_local_dkv", combined=True, restore_o=True, local_dkv=True),
    PanelPlan("combined_long_first", combined=True, long_first=True),
    PanelPlan("combined_traversal", combined=True, flip_order=True),
    PanelPlan("combined_single", combined=True, group=1),
    PanelPlan("cute", cute=True),
    PanelPlan("combined_cute", combined=True, cute=True),
    PanelPlan("cute_long_first", cute=True, long_first=True),
    PanelPlan("combined_cute_long_first", combined=True, cute=True, long_first=True),
    PanelPlan("cute_small_query", cute=True, rows=64),
    PanelPlan("combined_cute_small_query", combined=True, cute=True, rows=64),
    PanelPlan("cute_restore_o", cute=True, restore_o=True),
    PanelPlan("combined_cute_restore_o", combined=True, cute=True, restore_o=True),
)


def core_axes(d, hq, hk, causal, batch, backward):
    """Projected CuTe coordinates. IDs index _mxfp8_cute.FWD and BWD."""
    if d == 64:
        forward = (8, 19, 16, 11, 12, 27, 26, 3, 25)
        grad = (31, 12, 34, 8, 17, 11, 18, 29)
    else:
        forward = (15, 10, 11, 13, 1, 18, 24)
        grad = (13, 16, 35, 10, 38, 9, 8)
    if causal:
        forward = ((19,) if d == 64 else (18,)) + forward
        grad = ((21,) if d == 64 else (22,)) + grad
    if batch % 4 == 0:
        forward += (21 if d == 64 else 20,)
        if d == 64:
            grad += (39,)
    if batch % 3 == 0 and d == 64:
        grad = (32,) + grad
    # A CTA can only combine query heads that own the same K and V.
    if hq % (4 * hk) == 0:
        grad = (19 if d == 64 else 20, *grad, 27 if d == 64 else 28)
    if hq % (2 * hk) == 0:
        grad = (36 if d == 64 else 37,) + grad
    return forward, grad if backward else ()


def panel_plan(index, schedule, batch):
    if type(index) is not int or not 0 <= index < len(PLANS):
        raise ValueError("invalid panel plan")
    plan = PLANS[index]
    if index and schedule != PANELS:
        raise ValueError("panel alternatives require schedule 8")
    if plan.group and batch % plan.group:
        raise ValueError("panel group must divide the batch")
    return plan


def uniform_panels(tokens, batch, bound):
    # This is a proof for every legal replay, independent of sampled offsets.
    return batch % 4 == 0 and tokens == batch * bound and bound % 64 == 0


def candidates(tokens, batch, bound, d, hk, causal, backward, extra_bytes=0, *, combined=False, native_dw=False,
               kv_extent=None, mx_backward=False, cute=False, hq=8, native_only=False):
    """Distinct, legal panel alternatives in search order, including the seed."""
    tk, max_k = kv_extent if kv_extent is not None else (tokens, bound)
    uniform = tk == tokens and max_k == bound and uniform_panels(tokens, batch, bound)
    wide = d == 128 and bound >= 1024
    if uniform:
        # Only MHA sets ALTERNATE at 8K. GQA64 still groups four sequences.
        local = (d == 128 and (not causal or bound > 512)) or (hk == 8 and bound == 8192)
        group = 1 if local else 4
    else:
        group = 2 if batch % 2 == 0 and max_k <= 2048 else 1
    # Eligibility for a persistent plan must hold for the largest T in its bucket.
    capacity = panel_bucket(tokens, batch, bound)[0]
    partial_bytes = 2 * 4 * panel_bucket(tk, batch, max_k)[0] * (8 - hk) * d
    # One composed trial alongside the existing independent alternatives.
    # Retain the full-bucket scratch check even for a short calibration pack.
    restore = backward and native_dw and 2 * capacity * hq * d <= extra_bytes
    local_dkv = backward and not causal and d == 64 and max_k >= 2048
    # The native short causal seed already uses this traversal.
    cute_long = causal and not (batch >= 16 and max(bound,max_k) <= 1024 and (d == 64 or hq % (4 * hk) == 0))
    small = kv_extent is not None and d == 64 and not causal
    def eligible(plan):
        return ((not plan.combined or combined) and (not plan.restore_o or restore)
                and (not plan.long_first or cute_long)
                and (not plan.rows or small))

    if native_only or batch > 64 or hq != 8 or hk not in (2, 8):
        # Plan zero is native CuTe. Avoid duplicate separate projections.
        return (0, *(i for i, p in enumerate(PLANS) if p.cute and eligible(p)
                     and (p.combined or p.long_first or p.rows or p.restore_o)))
    result = [0]
    partial = None
    for index, plan in enumerate(PLANS[1:], 1):
        if plan.cute:
            if cute and eligible(plan):
                result.insert(3 if plan.long_first or plan.rows else 1, index)
            continue
        # Pair projection reuse with one complementary attention change.
        # Keep the standalone alternatives so a losing combination is harmless.
        if plan.combined and (plan.long_first or plan.flip_order or plan.group):
            if combined and (plan.long_first if causal else
                             backward and (plan.group == 1 if group != 1 else plan.flip_order)):
                result.insert(4, index)
            continue
        if plan.projection_tile:
            if backward and mx_backward and (combined or not plan.combined):
                result.insert(3, index)
            continue
        if plan.local_dkv:
            if not local_dkv:
                continue
            if not plan.combined and not plan.restore_o:
                result.insert(1, index)
            elif plan.combined == combined and plan.restore_o == restore:
                result.insert(1, index)
            continue
        if plan.restore_o:
            if restore and (not plan.combined or combined):
                result.insert(1, index)
            continue
        if plan.combined:
            if combined:
                result.insert(2, index)
            continue
        if plan.long_first:
            if causal:
                result.insert(1, index)
            continue
        if plan.rows:
            if plan.rows == (128 if wide else 64):
                continue
        elif plan.stages:
            if d != 64:
                continue
        elif not backward:
            continue
        elif plan.offsets and not uniform:
            continue
        elif plan.group and (plan.group == group or batch % plan.group):
            continue
        elif plan.partial_kv:
            if hk != 8 and partial_bytes <= extra_bytes:
                # Put an explicitly budgeted scratch option in the quick prefix.
                partial = index
            continue
        result.append(index)
    if partial is not None:
        result.insert(6, partial)
    return tuple(result)


def panel_bucket(tokens, batch, bound):
    """Coarsen search identity only. Keep launch shapes and uniform proofs exact."""
    if uniform_panels(tokens, batch, bound):
        return (tokens, bound, True)
    # Respect the D128 forward and backward traversal decision boundaries.
    quantum = 256 if tokens < 4096 else 1024
    capacity = (tokens + quantum - 1) // quantum * quantum
    ceiling = (bound + 255) // 256 * 256
    if bound < 1024:
        ceiling = min(ceiling, 1023)
    return (capacity, ceiling, False)
