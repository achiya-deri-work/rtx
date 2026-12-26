"""Selector controls for the single-pool baseline."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

from rtx import _routing_hard as hard
from rtx.experimental_parallel_qb import select


@contextmanager
def policy(key):
    if key == "base":
        yield
        return
    name, threads = key.split("-")
    if name not in ("skip", "max", "both"):
        raise ValueError(key)
    op = partial(select, threads=int(threads), skip=name != "max", fast=name != "skip")
    with patch.object(
        hard, "_repair_step_fused", partial(hard._repair_step_fused, early_selector=op)
    ):
        yield
