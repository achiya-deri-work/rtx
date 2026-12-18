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


def _cross_profile(samples, tq, tk, batch, bounds):
    if samples is None:
        return None
    if isinstance(samples, torch.Tensor):
        raise TypeError("workload_samples must contain host lengths")
    pairs = []
    for row in samples:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ValueError("expected pairs of query and memory length lists")
        pairs.append([_profile([lengths], tokens, batch, bound)[0]
                      for lengths, tokens, bound in zip(row, (tq, tk), bounds, strict=True)])
    if not pairs:
        raise ValueError("workload_samples must be nonempty")
    return pairs


def _example(args, mask, lengths, checkpoint_norm=None, residual=None):
    from ..self_attention import _run

    tensors, cu, *options = args
    cross = len(tensors) > 9
    t = tensors[0].size(0)
    tk = tensors[9].size(0) if cross else t
    if lengths is not None:
        def offsets(row):
            return torch.tensor(list(accumulate(row, initial=0)), device=tensors[0].device, dtype=torch.int32)

        if cross:
            t, tk = map(sum, lengths)
            cu = tuple(map(offsets, lengths))
        else:
            t, cu = sum(lengths), offsets(lengths)
    # Only token-indexed leaves vary. Q and KV can shrink independently.
    extents = {0: t, 7: t, 8: t, 9: tk, 10: tk, 11: tk}
    inputs = tuple(None if x is None else (x[:extents[i]] if i in extents else x).detach().requires_grad_(grad)
                   for i, (x, grad) in enumerate(zip(tensors, mask[:len(tensors)], strict=True)))
    leaves = tuple(x for x in inputs if x is not None and x.requires_grad)
    if residual is not None:
        if residual is tensors[0]:
            residual = inputs[0]
        else:
            grad = mask[-1]
            mask = mask[:-1]
            residual = residual[:t].detach().requires_grad_(grad)
            if grad:
                leaves += (residual,)
    if checkpoint_norm is not None:
        # As with the projection parameters, keep a private set of leaves.
        checkpoint_norm = copy.deepcopy(checkpoint_norm)
        norms = checkpoint_norm if cross else (checkpoint_norm,)
        params = (p for norm in norms if norm is not None for p in norm.parameters())
        for p, grad in zip(params, mask[len(tensors):], strict=True):
            p.requires_grad_(grad)
            if grad:
                leaves += (p,)
    if leaves:
        x = inputs[0]
        gen = torch.Generator(device=x.device).manual_seed(7319)
        dy = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)

    def run(plan):
        y = _run(inputs, cu, *options, PANELS, plan, checkpoint_norm=checkpoint_norm, residual=residual)
        grads = torch.autograd.grad(y, leaves, dy) if leaves else ()
        return (y.detach(), *grads)

    return run


def _measure(args, mask, profile, choices, policy, checkpoint_norm=None, residual=None):
    # Repeated packs encode frequency without retaining duplicate graph inputs.
    def key(row):
        return tuple(map(tuple, row)) if len(args[0]) > 9 else tuple(row)
    counts = Counter(map(key, profile)) if profile else {None: 1}
    examples = [(weight, _example(args, mask, row, checkpoint_norm, residual)) for row, weight in counts.items()]
    return attention_plans.measure(examples, choices, policy)


def select_plan(args, key, mask, root, policy, samples, cache_only, *, checkpoint_norm=None, residual=None):
    from ..self_attention import _can_combine

    tensors, cu, bound, d, causal, _, config = args
    x = tensors[0]
    cross = len(tensors) > 9
    if cross:
        batch = cu[0].numel() - 1
        tk = tensors[9].size(0)
        profile = _cross_profile(samples, x.size(0), tk, batch, bound)
        kv_extent = tk, bound[1]
        bound = bound[0]
    else:
        batch = cu.numel() - 1
        profile = _profile(samples, x.size(0), batch, bound)
        kv_extent = None
    capacity, _, _ = panel_bucket(x.size(0), batch, bound)
    policy = attention_plans.effort(policy, any(mask))
    choices = candidates(x.size(0), batch, bound, d, tensors[2].size(0) // d, causal,
                         any(mask), config.max_extra_scratch_bytes,
                         kv_extent=kv_extent, combined=config.qkv_projection == "auto" and _can_combine(tensors, config),
                         mx_backward=config.output_backward == "mxfp8",
                         native_dw=config.output_backward == "bf16" and mask[4]
                         and config.output_storage in ("mxfp8", "mxfp8_square"))
    with torch.cuda.device(x.device):
        return attention_plans.select(
            "mxfp8_cross_attention" if cross else "mxfp8_self_attention",
            (capacity, 8*d, x.size(1)), key[1:], _revision(),
            choices, policy, root, lambda: _measure(args, mask, profile, choices, policy, checkpoint_norm, residual),
            cache_only=cache_only, profile=profile,
        )
