"""First-use and multi-pack calibration of FP32-dQ panel plans."""

import copy
import hashlib
import time
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path

import torch

from .._qk_mxfp8_schedule import PANELS, PLANS, panel_bucket
from ..self_attention import (
    _DEFAULT,
    MXFP8AttentionPlan,
    _packed_args,
    _plan_choices,
    _plan_key,
    _valid_plan,
    _validate_residual,
)
from . import attention_plans


@lru_cache(maxsize=1)
def _revision():
    root = Path(__file__).resolve().parents[1]
    source = hashlib.sha256(version("nvidia-cutlass-dsl").encode())
    for path in sorted([Path(__file__), root / "self_attention.py", root / "_attention_projection.py",
                        root / "qk_prologue.py", root / "autotune/attention_projection.py",
                        root / "autotune/attention_core.py", root / "autotune/packed_profiles.py",
                        root / "autotune/pingpong.py", root / "configs/pingpong.py",
                        root / "configs/mxfp8.py", root / "fp8.py", root / "fp8_bwd.py",
                        root / "kernels/mxfp8_fwd.py", root / "kernels/mxfp8_bwd.py",
                        root / "kernels/mxfp8_gemm.py", root / "kernels/mxfp8_quant.py",
                        root / "kernels/mxfp8_vector_quad.py", root / "_mlp_schedules.py",
                        root / "_mxfp8_cute.py", root / "_mxfp8_cute_projected.py",
                        root / "_mxfp8_gain.py", root / "kernels/mx_attention_cute.py",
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


def _example(args, mask, lengths, checkpoint_norm=None, residual=None, compile_options=None):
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
    inputs = []
    leaves = []
    weights = {}
    for i, (x, grad) in enumerate(zip(tensors, mask[:len(tensors)], strict=True)):
        if x is None:
            inputs.append(None)
            continue
        # Preserve tied projection parameters and their gradient accumulation.
        if 1 <= i <= 4 and id(x) in weights:
            inputs.append(weights[id(x)])
            continue
        value = (x[:extents[i]] if i in extents else x).detach().requires_grad_(grad)
        inputs.append(value)
        if 1 <= i <= 4:
            weights[id(x)] = value
        if grad:
            leaves.append(value)
    inputs, leaves = tuple(inputs), tuple(leaves)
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

    def forward(plan):
        return _run(inputs, cu, *options, PANELS, plan, checkpoint_norm=checkpoint_norm, residual=residual)

    compiled, active = None, None

    def run(plan):
        nonlocal compiled, active
        if compile_options is not None and plan != active:
            # A search can exceed Dynamo's per-code specialization limit.
            # Isolate each trial without resetting any model's compilation cache.
            def trial():
                return forward(plan)
            trial.__code__ = trial.__code__.replace()
            compiled = torch.compile(trial, dynamic=False, fullgraph=True, options=compile_options)
            active = plan
        y = forward(plan) if compiled is None else compiled()
        grads = torch.autograd.grad(y, leaves, dy) if leaves else ()
        return (y.detach(), *grads)

    return run


def _measure(args, mask, profile, choices, policy, checkpoint_norm=None, residual=None, compile_options=None):
    # Repeated packs encode frequency without retaining duplicate graph inputs.
    def key(row):
        return tuple(map(tuple, row)) if len(args[0]) > 9 else tuple(row)
    counts = Counter(map(key, profile)) if profile else {None: 1}
    examples = [(weight, _example(args, mask, row, checkpoint_norm, residual, compile_options))
                for row, weight in counts.items()]
    from .attention_core import measure
    return measure(args, mask, examples, choices, policy,
                   lambda budget: _opening(args, mask, examples, choices, budget))


def _opening(args, mask, examples, choices, policy):
    if args[-1].projection_precision == "mxfp8" and policy.max_trials >= 5:
        from .attention_projection import measure
        return measure(args, mask, examples, choices, policy)
    # Screen paired projections and attention first. A clear win on every
    # pack can avoid compiling the remaining Triton alternatives. Always
    # honor explicitly budgeted scratch trials and refinement requests.
    opening = tuple(i for i in choices[1:] if PLANS[i].cute)
    if (opening and 1 + len(opening) < policy.max_trials <= 8
            and policy.cache_behavior == "reuse" and not args[-1].max_extra_scratch_bytes):
        start = time.monotonic()
        workspace = attention_plans.TrialWorkspace()
        winner, results = attention_plans.measure(examples, (0, *opening), policy, workspace=workspace)
        remaining = policy.max_seconds - (time.monotonic() - start)
        if winner or remaining <= 0:
            return winner, results
        rest = tuple(i for i in choices[:policy.max_trials] if i not in opening)
        if len(rest) > 1:
            winner, later = attention_plans.measure(
                examples, rest, replace(policy, max_seconds=remaining), workspace=workspace
            )
            results.update(later)
        return winner, results
    return attention_plans.measure(examples, choices, policy)


def _compiler_options(options):
    if options is None:
        return None
    if not isinstance(options, dict) or any(type(k) is not str or type(v) not in (bool, int, float, str)
                                            for k, v in options.items()):
        raise TypeError("compile_options must be a dict of scalar Inductor settings")
    if options.get("triton.cudagraphs", False) is not False:
        raise ValueError("leave triton.cudagraphs disabled during attention calibration")
    return {**options, "triton.cudagraphs": False}


def select_plan(args, key, mask, root, policy, samples, cache_only, *, checkpoint_norm=None,
                residual=None, compile_options=None, shortlist=None):
    tensors, cu, bound, d, *_ = args
    x = tensors[0]
    cross = len(tensors) > 9
    if cross:
        batch = cu[0].numel() - 1
        tk = tensors[9].size(0)
        profile = _cross_profile(samples, x.size(0), tk, batch, bound)
        bound = bound[0]
    else:
        batch = cu.numel() - 1
        profile = _profile(samples, x.size(0), batch, bound)
    capacity, _, _ = panel_bucket(x.size(0), batch, bound)
    policy = attention_plans.effort(policy, any(mask))
    choices = _plan_choices(args, mask)
    options = _compiler_options(compile_options)
    from .packed_profiles import histogram
    identity = histogram(profile, paired=cross) if batch > 64 else profile
    context = key[1:] if options is None else (*key[1:], "inductor", tuple(sorted(options.items())))
    if batch > 64:
        context = (*context, identity)
    with torch.cuda.device(x.device):
        return attention_plans.select(
            "mxfp8_cross_attention" if cross else "mxfp8_self_attention",
            (capacity, tensors[1].size(0), x.size(1)), context, _revision(),
            choices, policy, root, lambda: _measure(args, mask, profile, choices, policy, checkpoint_norm, residual, options),
            cache_only=cache_only, profile=identity, shortlist=shortlist,
            valid_plan=lambda i: _valid_plan(i, choices, args[-1], mask, args[0][1:4], capacity, args),
        )


def tune_mxfp8_attention(
    x, q_weight, k_weight, v_weight, out_weight, *, head_dim, cu_seqlens, max_seqlen,
    memory=None, cu_seqlens_k=None, max_seqlen_k=None, qk_weight=None, log_gain=None,
    sin=None, cos=None, sin_k=None, cos_k=None, causal=False, eps=1e-5, config=_DEFAULT,
    residual=None, workload_samples=None, tuning_policy=None, autotune_cache_dir=None, cache_only=False,
    compile_options=None,
) -> MXFP8AttentionPlan:
    """Prepare a projected MXFP8 plan before compilation or capture.

    Match mxfp8_attention arguments and gradient requirements. Supply host
    length vectors for self-attention or pairs of vectors for cross-attention.
    Repeating a pack increases its weight. Cache-only misses return the seed.
    Pass compile_options={} or scalar Inductor options for static fullgraph
    calibration. The default measures eager CUDA graph replays.
    """
    if torch.compiler.is_compiling():
        raise RuntimeError("tune_mxfp8_attention runs outside compilation")
    if type(cache_only) is not bool:
        raise TypeError("cache_only must be a bool")
    tensors = (x, q_weight, k_weight, v_weight, out_weight, qk_weight, log_gain, sin, cos)
    args = _packed_args(tensors, memory, cu_seqlens, max_seqlen, sin_k, cos_k,
                        cu_seqlens_k, max_seqlen_k, head_dim, causal, eps, config)
    _validate_residual(x, residual)
    key, mask = _plan_key(args, residual=residual)
    index = select_plan(args, key, mask, autotune_cache_dir, tuning_policy,
                        workload_samples, cache_only, residual=residual, compile_options=compile_options)
    return MXFP8AttentionPlan(key, index)
