"""Explicit preflight of NVFP4 routed training on full SM120 top-4 panels."""

import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from .._nvfp4_moe import _panel_schedule
from ..kernels.mxfp8 import MXFP8Problem
from .winners import (
    load_runtime_winner,
    runtime_tuning_lock,
    runtime_winner_key,
    save_runtime_winner,
)


@dataclass(frozen=True)
class PanelSelection:
    config: str
    extra_saved_bytes: int
    timings_ms: dict[str, float]
    cache_hit: bool = False


def candidates(shape, policy, *, mode, phase, capability):
    # Payload changes per layer relative to retaining the dense BF16 product.
    # The preactivations and routed output are common to all three schedules.
    choices = {"current": 0}
    if (
        phase != "train"
        or mode != "amax"
        or capability != (12, 0)
        or not policy.allow_saved_moe
        or _panel_schedule(*shape) is None
    ):
        return choices
    _, d, e, c, _, h = shape
    weights = 3 * e * d * h * 33 // 32
    elements = e * c * h
    for name, delta in (
        ("recompute", weights - 2 * elements),
        ("packed", weights - elements * 31 // 32),
    ):
        if delta <= policy.max_extra_saved_bytes and len(choices) < policy.max_trials:
            choices[name] = delta
    return choices


def _cache_key(shape, device, pools, choices, policy):
    n, d, e, c, k, h = shape
    source = sha256()
    root = Path(__file__).resolve().parents[1]
    for p in (
        "autotune/nvfp4_experts.py",
        "moe.py",
        "_nvfp4_moe.py",
        "_moe_execution.py",
        "kernels/mxfp8_saved.py",
        "kernels/nvfp4_moe.py",
        "kernels/nvfp4_gemm.py",
        "_nvfp4_expert_dual.py",
        "kernels/nvfp4_expert_dual.py",
        "kernels/nvfp4_moe_backward.py",
        "kernels/mxfp8_moe_saved.py",
        "kernels/mxfp8_saved_dw.py",
    ):
        source.update((root / p).read_bytes())
    identity = (
        e,
        c,
        k,
        pools,
        tuple(choices),
        policy.finalist_margin,
        policy.samples,
        policy.calls_per_sample,
        policy.warmup,
    )
    source.update(repr(identity).encode())
    return runtime_winner_key(
        "nvfp4_expert_training",
        MXFP8Problem(n, h, d),
        device=device,
        variant=source.hexdigest()[:24],
        kernel_revision=1,
    )


def _capture(args, dy, name, policy):
    from ..moe import nvfp4_routed_experts
    from ..routing import BalancedRouting

    x, gu, down, ids, w, inv = args

    def forward(x, gu, down, w):
        return nvfp4_routed_experts(
            x, gu, down, BalancedRouting(ids, w, inv), training_plan=name
        )

    compiled = torch.compile(
        forward,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )
    leaves = (x, gu, down, w)

    def step():
        y = compiled(*leaves)
        return (y, *torch.autograd.grad(y, leaves, dy))

    for _ in range(policy.warmup):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = step()
    graph.replay()
    return graph, outputs, compiled


def _search(args, choices, policy, progress):
    x, gu, down, ids, w, inv = (
        t.clone() if t.is_inference() else t.detach() for t in args
    )
    for t in (x, gu, down, w):
        t.requires_grad_(True)
    gen = torch.Generator(device=x.device).manual_seed(policy.seed)
    dy = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=gen)
    arms = {}
    start = time.monotonic()
    for name in choices:
        if name != "current" and time.monotonic() - start >= policy.max_seconds:
            break
        arm = _capture((x, gu, down, ids, w, inv), dy, name, policy)
        if name == "current":
            if not all(z.isfinite().all().item() for z in arm[1]):
                raise ValueError("Nonfinite expert reference")
            start = time.monotonic()
        elif not all(
            torch.equal(a, b) for a, b in zip(arm[1], arms["current"][1], strict=True)
        ):
            if progress:
                progress(f"{name} rejected by forward and gradient comparison")
            continue
        arms[name] = arm
    timings = {name: [] for name in arms}
    for i in range(policy.samples):
        order = list(arms)
        for name in order if i % 2 == 0 else order[::-1]:
            graph = arms[name][0]
            graph.replay()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(policy.calls_per_sample):
                graph.replay()
            b.record()
            b.synchronize()
            timings[name].append(a.elapsed_time(b) / policy.calls_per_sample)
    times = {name: median(values) for name, values in timings.items()}
    if progress:
        progress(f"Joint expert times in ms {times}")
    winner = min(times, key=times.get)
    if times[winner] >= times["current"] * (1 - policy.finalist_margin):
        winner = "current"
    return PanelSelection(winner, choices[winner], times)


def tune_experts(
    x, gu, down, route, *, mode, phase, pools, policy, root, progress=None
):
    from ..moe import _validate

    _validate(x, gu, down, *route)
    shape = (*x.shape, *route.expert_ids.shape, route.inverse.size(1), down.size(2))
    choices = candidates(
        shape,
        policy,
        mode=mode,
        phase=phase,
        capability=torch.cuda.get_device_capability(x.device),
    )
    if len(choices) == 1:
        return PanelSelection("current", 0, {})
    key = _cache_key(shape, x.device, pools, choices, policy)
    with runtime_tuning_lock(key, root=root):
        if policy.cache_behavior == "reuse":
            info = {}
            name = load_runtime_winner(
                key,
                lambda cfg: cfg["plan"],
                root=root,
                rejection=lambda name: (
                    None if isinstance(name, str) and name in choices else "ineligible"
                ),
                metadata_out=info,
            )
            if name is not None:
                return PanelSelection(
                    name, choices[name], info.get("timings_ms", {}), True
                )
        caller = torch.cuda.current_stream(x.device)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(caller)
        try:
            with (
                torch.cuda.stream(stream),
                torch.inference_mode(False),
                torch.enable_grad(),
            ):
                result = _search((x, gu, down, *route), choices, policy, progress)
        finally:
            caller.wait_stream(stream)
        if len(result.timings_ms) == len(choices):
            save_runtime_winner(
                key,
                {"plan": result.config},
                config_id=result.config,
                root=root,
                median_ms=result.timings_ms[result.config],
                metadata={"timings_ms": result.timings_ms},
            )
        return result
