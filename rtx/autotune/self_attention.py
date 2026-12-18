"""First-use and multi-pack calibration of FP32-dQ panel plans."""

import copy
import hashlib
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import torch

from .._qk_mxfp8_schedule import PANELS, candidates, panel_bucket
from . import attention_plans


@lru_cache(maxsize=1)
def _revision():
    root = Path(__file__).resolve().parents[1]
    source = hashlib.sha256()
    for path in sorted([Path(__file__), root / "self_attention.py", root / "qk_prologue.py",
                        root / "kernels/qk_prologue.py", *root.glob("_qk_mxfp8*.py"),
                        *root.glob("kernels/qk_mxfp8*.py"), root / "autotune/mxfp8_attention.py", root / "autotune/attention_plans.py"]):
        source.update(path.read_bytes())
    return source.hexdigest()


def _profile(samples, tokens, batch, bound):
    if samples is None:
        return None
    if isinstance(samples, torch.Tensor):
        raise TypeError("workload_samples must contain host lengths")
    result = []
    for row in samples:
        if not isinstance(row, (list, tuple)) or len(row) != batch or any(
                type(n) is not int or not 0 <= n <= bound for n in row):
            raise ValueError("expected one host length per slot within max_seqlen")
        total = sum(row)
        if (not 0 < total <= tokens or
                panel_bucket(total, batch, bound) != panel_bucket(tokens, batch, bound)):
            raise ValueError("sample must fit x and share its attention bucket")
        result.append(list(row))
    if not result:
        raise ValueError("workload_samples must be nonempty")
    return result


def _example(args, mask, lengths, checkpoint_norm=None):
    from ..self_attention import _run

    tensors, cu, *options = args
    t = tensors[0].size(0)
    if lengths is not None:
        t = sum(lengths)
        cu = torch.tensor(list(accumulate(lengths, initial=0)), device=cu.device, dtype=cu.dtype)
    # Keep detached leaves alive through all replays. Only token-indexed inputs
    # change extent, and projection and normalization parameters stay shared.
    inputs = tuple(None if x is None else (x[:t] if i in (0, 7, 8) else x).detach().requires_grad_(grad)
                   for i, (x, grad) in enumerate(zip(tensors, mask[:len(tensors)], strict=True)))
    leaves = tuple(x for x in inputs if x is not None and x.requires_grad)
    if checkpoint_norm is not None:
        # As with the projection parameters, keep a private set of leaves.
        checkpoint_norm = copy.deepcopy(checkpoint_norm)
        for p, grad in zip(checkpoint_norm.parameters(), mask[len(tensors):], strict=True):
            p.requires_grad_(grad)
            if grad:
                leaves += (p,)
    if leaves:
        x = inputs[0]
        gen = torch.Generator(device=x.device).manual_seed(7319)
        dy = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)

    def run(plan):
        y = _run(inputs, cu, *options, PANELS, plan, checkpoint_norm=checkpoint_norm)
        grads = torch.autograd.grad(y, leaves, dy) if leaves else ()
        return (y.detach(), *grads)

    return run


def _measure(args, mask, profile, choices, policy, checkpoint_norm=None):
    # Repeated packs encode frequency without retaining duplicate graph inputs.
    counts = Counter(tuple(row) for row in profile) if profile else {None: 1}
    examples = [(weight, _example(args, mask, row, checkpoint_norm)) for row, weight in counts.items()]
    return attention_plans.measure(examples, choices, policy)


def select_plan(args, key, mask, root, policy, samples, cache_only, *, checkpoint_norm=None):
    from ..self_attention import _can_combine

    tensors, cu, bound, d, causal, _, config = args
    x = tensors[0]
    batch = cu.numel() - 1
    capacity, _, _ = panel_bucket(x.size(0), batch, bound)
    policy = attention_plans.effort(policy, any(mask))
    profile = _profile(samples, x.size(0), batch, bound)
    choices = candidates(x.size(0), batch, bound, d, tensors[2].size(0) // d, causal,
                         any(mask), config.max_extra_scratch_bytes,
                         combined=config.qkv_projection == "auto" and _can_combine(tensors, config))
    with torch.cuda.device(x.device):
        return attention_plans.select(
            "mxfp8_self_attention", (capacity, 8*d, x.size(1)), key[1:], _revision(),
            choices, policy, root, lambda: _measure(args, mask, profile, choices, policy, checkpoint_norm),
            cache_only=cache_only, profile=profile,
        )
