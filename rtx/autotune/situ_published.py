"""Bounded search for training with current optimizer-published BF16 maxima."""

import time
from dataclasses import asdict, dataclass, replace
from statistics import median

import torch

from ..experimental_situ_step import _validate_published, published_situ_experts
from .core import DiscreteKernelAdapter, KernelContext, stable_id
from .first_hit import FirstHitPolicy, tune_first_hit
from .legacy import DeviceFingerprint
from .measurement import capture_graph, measure_graph_batches
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error
from .preparation_runtime import _warm_measurement_graph
from .store import JsonlTuningStore


@dataclass(frozen=True)
class PublishedPreparation:
    reverse: bool = True
    early_quarters: int = 4
    peak_warps: int = 0

    def __post_init__(self):
        if type(self.peak_warps) is not int or self.peak_warps not in (0, 4, 16):
            raise ValueError("Expected peak_warps of 0, 4 or 16")
        if (
            type(self.reverse) is not bool
            or type(self.early_quarters) is not int
            or not 0 <= self.early_quarters <= 4
        ):
            raise ValueError(
                "Expected a direction and zero through four early quarters"
            )


def _choices(direct=False):
    base = tuple(
        PublishedPreparation(reverse, early)
        for early in (4, 0, 2, 1, 3)
        for reverse in (True, False)
    )

    if not direct:
        return base
    # Keep the serial reference, then cover both reduction sizes and both
    # traversal directions at full and partial overlap in the first ten trials.
    first = [base[0], base[2]]
    for q in (0, 1):
        for reverse in (True, False):
            for warps in (16, 4):
                first.append(PublishedPreparation(reverse, q, warps))
    all_plans = [replace(cfg, peak_warps=w) for cfg in base for w in (0, 16, 4)]
    return tuple(dict.fromkeys([*first, *all_plans]))


def tune_published_situ_preparation(
    x,
    gu,
    down,
    route,
    peaks,
    *,
    schedule,
    graph_cast=False,
    output_dir="autotune_results/situ_published",
    max_trials=10,
    time_budget_s=90,
    progress=None,
):
    """Measure full F+B with current peaks before compile or graph capture.

    Use **asdict(result.config) with published_situ_experts. Caller owns
    peak freshness. Candidate checks use the serial path at the same schedule.
    The optimizer is outside the measurement and never touches the inputs.
    """
    if torch.compiler.is_compiling() or not x.is_cuda:
        raise ValueError("Tune on CUDA before compilation")
    _validate_published(x, gu, down, route, peaks, schedule, True, graph_cast)
    from ..experimental_situ_eden import _check_buffers

    e, d = gu.shape[0], x.shape[1]
    if e * d % 1024 or any(t.data_ptr() % 16 for t in (x, *peaks)):
        raise ValueError("Expected aligned input and complete peak blocks")
    _check_buffers(
        x.device, peaks, [((2 * e * d,), torch.bfloat16), ((e * d,), torch.bfloat16)]
    )
    ids, weights, inverse = route
    direct = e == 32 and d == 512 and x.shape[0] in (4096, 8192)
    plans = _choices(direct)
    with torch.cuda.device(x.device), torch.enable_grad():
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Tune before graph capture")
        ctx = KernelContext(
            "situ_published_preparation",
            2,
            {
                "shape": [*x.shape, *ids.shape, inverse.size(1), down.size(2)],
                "schedule": asdict(schedule),
                "graph_cast": graph_cast,
                "phase": "training",
                "execution": "eager_graph",
                "scaling": "published_current_square_weights_46",
            },
            device=DeviceFingerprint.current(x.device).as_dict(),
        )
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.random.fork_rng(devices=[x.device]):
            args = tuple(t.detach().requires_grad_() for t in (x, gu, down, weights))
            dy = state = ref = after = None

            def run(plan):
                y = published_situ_experts(
                    *args[:3],
                    (ids, args[3], inverse),
                    peaks,
                    schedule=schedule,
                    graph_cast=graph_cast,
                    **asdict(plan),
                )
                return y.detach(), *torch.autograd.grad(y, args, dy)

            def evaluate(plan):
                nonlocal dy, state, ref, after
                if ref is None:
                    torch.cuda.manual_seed(711)
                    dy = torch.randn_like(x, dtype=torch.float32)
                    state = torch.cuda.get_rng_state(x.device)
                    ref = run(plans[0])
                    after = torch.cuda.get_rng_state(x.device)
                    if not all(torch.isfinite(v).all() for v in ref):
                        raise ValueError("Nonfinite serial training reference")
                start = time.monotonic()
                try:
                    torch.cuda.set_rng_state(state, x.device)
                    actual = run(plan)
                    if not torch.equal(
                        after, torch.cuda.get_rng_state(x.device)
                    ) or not all(
                        torch.equal(
                            a.contiguous().view(torch.uint8),
                            b.contiguous().view(torch.uint8),
                        )
                        for a, b in zip(actual, ref, strict=True)
                    ):
                        return TrialOutcome(
                            "correctness_error",
                            error="Changed output, gradient or generator state",
                        )
                    graph = torch.cuda.CUDAGraph()
                    with capture_graph(graph, stream):
                        results = run(plan)
                    compile_ms = 1000 * (time.monotonic() - start)
                    _warm_measurement_graph(graph)
                    times, meta = measure_graph_batches(
                        graph, samples=11, calls_per_sample=8, device=x.device
                    )
                    if not all(torch.isfinite(v).all() for v in results):
                        return TrialOutcome(
                            "correctness_error", error="Nonfinite graph replay"
                        )
                    return TrialOutcome(
                        "ok",
                        median_ms=median(times),
                        timings_ms=times,
                        compile_ms=compile_ms,
                        metadata=meta,
                    )
                except Exception as exc:  # noqa: BLE001 - isolate nonfatal trial compiler errors
                    raise_if_fatal_device_context_error(exc)
                    return TrialOutcome("runtime_error", error=str(exc))

            adapter = DiscreteKernelAdapter(
                context=ctx,
                initial_config=plans[0],
                axes={
                    "early_quarters": (4, 0, 2, 1, 3),
                    "reverse": (True, False),
                    "peak_warps": (0, 4, 16) if direct else (0,),
                },
                config_id_fn=lambda p: stable_id(asdict(p)),
                serialize_fn=asdict,
                deserialize_fn=lambda d: PublishedPreparation(**d),
                update_fn=lambda p, k, v: replace(p, **{k: v}),
                evaluator=evaluate,
                rejection_fn=lambda p: (
                    None
                    if p in plans
                    else ("configuration", "Unknown published preparation")
                ),
            )
            try:
                return tune_first_hit(
                    adapter,
                    JsonlTuningStore(output_dir),
                    plans,
                    policy=FirstHitPolicy(max_trials=max_trials, seconds=time_budget_s),
                    progress=progress,
                )
            finally:
                stream.synchronize()
