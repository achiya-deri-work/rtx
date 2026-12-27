"""Explicit lifetime boundary for serial, fixed-shape hard routing."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import _routing_reference as reference


class _Arena:
    def __init__(self, scores):
        n, e = scores.shape
        self.tie = reference._deterministic_tie_break(n, e, device=scores.device, magnitude=1e-6)
        self.token = torch.arange(n, device=scores.device, dtype=torch.int64)[:, None]
        self.stream = torch.cuda.Stream(device=scores.device)
        self.pools = tuple(torch.cuda.graph_pool_handle() for _ in range(3))


class _SerialWorkspace:
    def __init__(self):
        self.key = object()
        self.arenas = {}

    def arena(self, scores, stream):
        # Called only by the serialized cold plan builder under the plan cache lock.
        key = scores.device, stream.cuda_stream, tuple(scores.shape)
        if key not in self.arenas:
            self.arenas[key] = _Arena(scores)
        return self.arenas[key]


_current = ContextVar("rtx_serial_routing", default=None)


@contextmanager
def serial_routing_workspace():
    """Share temporary storage across sequential fixed-shape BalancedRouter layers.

    Enclose preparation, warmup and capture in one scope. All graph replays
    prepared in this scope must remain serialized on their original stream,
    including after scope exit. Give independent execution lanes separate
    scopes. Scores, quotas, phase and assignments stay private per plan.
    This includes sequence_sinkhorn_pooled with fixed total tokens and
    changing offsets. Independent packed pools use a separate builder.
    """
    scope = _current.set(_SerialWorkspace())
    try:
        yield
    finally:
        _current.reset(scope)
