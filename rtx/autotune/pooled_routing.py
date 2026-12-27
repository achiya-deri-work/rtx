"""Explicit, distribution-aware tuning of real-row transport on a packed bucket."""

import hashlib
import itertools
import time
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch

from .._routing_pooled import segmented_transport
from .._routing_varlen import validate_cu
from ..routing import SinkhornKernelConfig
from . import attention_plans
from .packed_profiles import histogram


@lru_cache(maxsize=1)
def _revision():
    from importlib.metadata import version

    digest = hashlib.sha256(version("nvidia-cutlass-dsl").encode())
    root = Path(__file__).resolve().parents[1]
    for file in (
        "autotune/pooled_routing.py",
        "autotune/packed_profiles.py",
        "autotune/attention_plans.py",
        "_routing_pooled.py",
        "routing.py",
        "kernels/routing_pooled.py",
        "kernels/routing_flat.py",
        "kernels/routing_sinkhorn.py",
        "kernels/routing_varlen.py",
    ):
        digest.update((root / file).read_bytes())
    return digest.hexdigest()


def schedules(seed, train):
    # Row warps and segment strides are coupled through the CTA width.
    variants = [
        SinkhornKernelConfig(t, 1, g)
        for t, g in [
            (256, 8),
            (128, 8),
            (256, 4),
            (64, 4),
            (64, 8),
            (128, 2),
            (64, 2),
            (256, 2),
            (64, 1),
            (128, 1),
            (256, 1),
            (128, 4),
        ]
    ]
    pairs = [(seed.forward, seed.backward)]
    for v in variants:
        pairs.append((v, v if train else seed.backward))
    if train:
        for v in variants:
            pairs.extend(((seed.forward, v), (v, seed.backward)))
    return tuple(replace(seed, forward=a, backward=b) for a, b in dict.fromkeys(pairs))


def tune(router, x, cu, samples, phase, policy, root, progress):
    if torch.compiler.is_compiling() or not x.is_cuda or router.backend == "torch":
        raise ValueError("Warm pooled routing eagerly on CUDA")
    if phase not in ("train", "forward") or cu is None:
        raise ValueError("Expected cu_seqlens and phase train/forward")
    validate_cu(x, cu)
    train = phase == "train"
    t, b, e, k = len(x), cu.numel() - 1, router.num_experts, router.top_k
    if router.padding == "error" and t * k % e:
        raise ValueError("Pooled token count*K is not divisible by E")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Tune before CUDA graph capture")
    if samples is None:
        offsets = cu.tolist()
        if offsets[0] or offsets[-1] != t:
            raise ValueError("Invalid cu_seqlens")
        samples = [[z - a for a, z in itertools.pairwise(offsets)]]
    if (
        not isinstance(samples, (list, tuple))
        or not samples
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != b
            or any(type(n) is not int or n < 0 for n in row)
            or sum(row) != t
            for row in samples
        )
    ):
        raise ValueError(
            "Each workload sample must contain nonnegative host lengths for the same T and B"
        )
    profile = histogram(samples)
    steps = router.sinkhorn_iterations
    plans = schedules(router.config, train)
    choices = tuple(range(len(plans)))
    policy = attention_plans.effort(policy or router.tuning_policy, train)
    context = (phase, b, steps, profile, tuple(tuple(c.to_token()) for c in plans))

    def evaluate():
        with torch.no_grad():
            scores = router.log_affinities(x).detach().contiguous()
        scores.requires_grad_(train)
        g = torch.Generator(device=x.device).manual_seed(731)
        dy = (
            torch.randn(scores.shape, device=x.device, generator=g, dtype=scores.dtype)
            if train
            else None
        )

        def example(row):
            offsets = torch.tensor(
                list(itertools.accumulate(row, initial=0)),
                device=x.device,
                dtype=torch.int32,
            )

            def run(i):
                y, p = segmented_transport(scores, offsets, k, steps, plans[i])
                grads = torch.autograd.grad(y, scores, dy) if train else ()
                return y.detach(), p, *grads

            return run

        examples = [
            (count, example(row)) for row, count in Counter(map(tuple, samples)).items()
        ]
        # Every promoted schedule must complete every pack, even on a cold compiler.

        start = time.monotonic()
        workspace = attention_plans.TrialWorkspace()
        results = {}
        for i in choices[1 : policy.max_trials]:
            remaining = policy.max_seconds - (time.monotonic() - start)
            if remaining <= 0:
                break
            _, measured = attention_plans.measure(
                examples,
                (0, i),
                replace(policy, max_seconds=remaining),
                tolerance=2e-5,
                workspace=workspace,
            )
            results.update(measured)
            if progress is not None:
                progress({"trial": i, "complete": i in measured})
        return attention_plans.best_plan(results, policy.finalist_margin, 0), results

    with (
        torch.cuda.device(x.device),
        torch.inference_mode(False),
        torch.set_grad_enabled(train),
    ):
        winner = attention_plans.select(
            "pooled_sinkhorn",
            (t, e, k),
            context,
            _revision(),
            choices,
            policy,
            root or router.autotune_cache_dir,
            evaluate,
            profile=profile,
            cache_only=router.autotune == "cache",
        )
    key = (x.device.index, t, b, train)
    if len(router._pooled_plans) >= 64 and key not in router._pooled_plans:
        router._pooled_plans.pop(next(iter(router._pooled_plans)))
    router._pooled_plans[key] = plans[winner]
    return plans[winner]
