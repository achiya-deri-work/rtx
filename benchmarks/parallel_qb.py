"""Construct the study controls alongside the library pool implementation."""

from rtx import _routing_hard as hard
from rtx import _routing_reference as ref
from rtx.experimental_parallel_qb import _build, bounded_tie

from .repair_max import policy

__all__ = ["bounded_tie", "build", "hard", "ref"]


def build(x, b, *, fast=True, factory=hard.HardRoutingPlan, **kwargs):
    if b != 1:
        return _build(x, b, factory=factory, **kwargs)
    if kwargs:
        raise ValueError("Global control uses the original schedule")
    with policy("both-256" if fast else "base"):
        return factory(
            x,
            4,
            5,
            64,
            qb_backend="native_warp_fused",
            qb_threads=256,
            quota_cache_items=4,
            quota_threads=256,
            quota_early_exit=True,
            wide_repair=True,
            narrow_repair=True,
        )
