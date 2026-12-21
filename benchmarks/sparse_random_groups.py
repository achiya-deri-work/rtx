"""Per-sample Sinkhorn and randomized hard pools for the 303M, 4× encoder study.

Every ten updates visit the same ten partitions, in random order. This RNG
never supplies training examples, masks or model parameters. Only routing
rows are permuted. Attention, labels and the input stream keep their order.
"""

from dataclasses import replace

import numpy as np
import torch

from rtx import _routing_varlen as packed
from rtx._routing_sequence import _Transport
from rtx.routing import BalancedRouting

SAMPLES, LENGTH, EXPERTS, TOP_K = 60, 512, 60, 4
MULTIPLE = EXPERTS // TOP_K
# A singleton needs 35 assignments per expert. Merging pools cannot increase
# the sum of their rounded capacities. Keep one bank aligned to the GEMM tile.
SLOTS = SAMPLES * ((LENGTH + MULTIPLE - 1) // MULTIPLE)
ROWS = SLOTS * MULTIPLE
CAPACITY = ((SLOTS + 127) // 128) * 128
PATTERNS = (
    [1] * 60, [3] * 20, [5] * 12, [15] * 4, [30] * 2, [60],
    [15, 45], [30, 15, 15], [1] * 6 + [3] * 3 + [5] * 3 + [30],
    [1] * 5 + [3] * 5 + [5] * 5 + [15],
)


def schedule(seed, steps):
    rng = np.random.default_rng(870000 + seed)
    return [
        (rng.permutation(PATTERNS[k]).tolist(), rng.permutation(SAMPLES).tolist())
        for _ in range(0, steps, len(PATTERNS))
        for k in rng.permutation(len(PATTERNS))
    ][:steps]


def compact_layout(sizes, order):
    """One pool ID per 15 scheduled rows and 60 entries of permutation data."""
    if sum(sizes) != SAMPLES or min(sizes) < 1 or sorted(order) != list(range(SAMPLES)):
        raise ValueError("Expected a partition and permutation of 60 sequences")
    lengths = np.zeros(SAMPLES, dtype=np.int32)
    lengths[:len(sizes)] = np.asarray(sizes) * LENGTH
    real = np.cumsum(np.r_[np.int32(0), lengths], dtype=np.int32)
    counts = (lengths + MULTIPLE - 1) // MULTIPLE
    slots = np.cumsum(np.r_[np.int32(0), counts], dtype=np.int32)
    ids = np.full(SLOTS, SAMPLES - 1, dtype=np.int32)
    ids[:slots[-1]] = np.repeat(np.arange(SAMPLES), counts)
    return np.concatenate((slots, real, np.asarray(order, dtype=np.int32), ids))


def expand_layout(compact):
    """Expand only once per update on the training stream, shared by all layers."""
    slots, real, order, ids = compact.split((SAMPLES+1, SAMPLES+1, SAMPLES, SLOTS))
    rows = torch.arange(ROWS, device=compact.device)
    group = ids[rows // MULTIPLE].long()
    local = rows - slots[group].long() * MULTIPLE
    token = real[group] + local
    seq = (token // LENGTH).clamp_max(SAMPLES-1)
    mapping = torch.where(token < real[group+1], order[seq] * LENGTH + token % LENGTH, -1)
    return slots * MULTIPLE, slots.clone(), group, local, mapping.int()


@torch.compiler.assume_constant_result
def _hard_key(steps, token):
    key = packed.layout(SAMPLES * LENGTH, SAMPLES, EXPERTS, TOP_K, steps, token, False)
    return (*key[:4], ROWS, CAPACITY, *key[6:])


def route(router, x, layout, *, wide=True):
    cu, physical, sequence, local, mapping = layout
    if (x.size(0), router.num_experts, router.top_k) != (SAMPLES * LENGTH, EXPERTS, TOP_K):
        raise ValueError("Expected 60 sequences of length 512, 60 experts and top-4")
    token = tuple(router.config.to_token())
    steps = router.sinkhorn_iterations
    scores = router.log_affinities(x).contiguous()
    logp, prob = _Transport.apply(scores, LENGTH, TOP_K, steps, token)
    torch._assert_async(torch.isfinite(logp).all(), "Nonfinite sequence transport")
    key = _hard_key(steps, token)
    # Dummies enter QB with uniform scores and have zero weight and gradient.
    index = mapping.long().clamp_min(0)
    lp = logp.index_select(0, index)
    pr = torch.where(mapping[:, None] >= 0, prob.index_select(0, index), TOP_K / EXPERTS)
    ids = torch.empty((ROWS, TOP_K), device=x.device, dtype=torch.int64)
    status = torch.empty(2 * SAMPLES * EXPERTS, device=x.device, dtype=torch.int64)
    packed.hard_execute(
        [pr, cu, sequence, local], ids, status, packed._flat(key),
        router.dual_iterations, router.repair_rounds, list(token), id(router),
        segmented_wide=wide,
    )
    loads, caps = status.chunk(2)
    torch._assert_async((loads == caps).all(), "Hard quotas failed")
    return BalancedRouting(*packed.SelectedMetadata.apply(
        lp, ids, cu, physical, sequence, mapping, key
    ))


class Schedule:
    """Own stable CUDA graph inputs and a compact on-device schedule."""

    def __init__(self, model, seed, steps, *, wide=True):
        self.entries = schedule(seed, steps)
        device = next(model.parameters()).device
        self.compact = torch.from_numpy(np.stack([
            compact_layout(sizes, order) for sizes, order in self.entries
        ])).to(device)
        self.buffers = expand_layout(self.compact[0])
        self.expand = torch.compile(expand_layout, fullgraph=True, dynamic=False,
                                    options={"triton.cudagraphs": False})
        self.step(1)
        self.set([15] * 4)
        for layer in model.blocks:
            router = layer.router
            router.config = replace(
                router.config, packed_row_backend="warp", packed_repair_backend="split_warp",
                quota_cache_items=4 if wide else 0, quota_early_exit=wide,
                quota_threads=256, packed_column_cache_items=16,
            )
            router._refresh_selection_spec()
            layer.hard_layout = self.buffers
            layer.segmented_wide = wide
        if not wide:
            # Compile the generic selector before the nested plan warmup.
            key = _hard_key(router.sinkhorn_iterations, tuple(router.config.to_token()))
            packed.compiled(key, device.index)

    def set(self, sizes):
        src = torch.from_numpy(compact_layout(sizes, range(SAMPLES))).to(self.compact.device)
        self._copy(expand_layout(src))

    def _copy(self, tensors):
        for dst, src in zip(self.buffers, tensors, strict=True):
            dst.copy_(src, non_blocking=True)

    def step(self, i):
        self._copy(self.expand(self.compact[i-1]))

    def check(self, trainer, example):
        losses = []
        for size in (15, 1, 60, 15):
            self.set([size] * (SAMPLES // size))
            losses.append(trainer.replay(example)[0].item())
        if not np.isfinite(losses).all() or abs(losses[0] - losses[-1]) > 1e-5:
            raise RuntimeError("Randomized pool graph replay changed the control loss")
