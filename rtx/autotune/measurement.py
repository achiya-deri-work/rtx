"""Timing-quality annotations shared by low-overhead runtime evaluators."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
import time


@dataclass
class TimingSession:
    last_end: float | None = None
    device: int | None = None
    incumbent_ms: float = math.inf
    pools: list = field(default_factory=list)

    def hot(self, device):
        return (self.device == device and self.last_end is not None
                and 0 <= time.monotonic() - self.last_end < 0.25)


_session = ContextVar("rtx_timing", default=None)


@contextmanager
def timing_session(family):
    """Never share thermal history across searches, devices or nested tuners."""
    enabled = family in {"mxfp8_recompute_mlp", "mxfp8_balanced_experts", "balanced_routing"}
    token = _session.set(TimingSession() if enabled else None)
    try:
        yield
    finally:
        _session.reset(token)


@contextmanager
def screen_against(incumbent_ms):
    """Only new search proposals can be screened. Never screen repeats."""
    session = _session.get()
    if session is None:
        yield
        return
    previous = session.incumbent_ms
    session.incumbent_ms = incumbent_ms
    try:
        yield
    finally:
        session.incumbent_ms = previous


@contextmanager
def capture_graph(graph, stream):
    """Capture an already warmed workload without flushing allocator caches.

    Callers join the producer and finish warmup before entry. Keep CUDA's
    default global capture checks and the graph's private allocation pool.
    """
    import torch
    session = _session.get()
    if session is None or torch.cuda.get_allocator_backend() != "native":
        with torch.cuda.graph(graph, stream=stream):
            yield
        return
    with torch.cuda.stream(stream):
        # The pool owner must outlive graph destruction. Dropping it on the
        # graph itself leaves retired segments reserved until empty_cache.
        # Never alias capture pools or reissue a retired pool ID.
        session.pools[:] = [p for p in session.pools if p.use_count() > 1]
        pool = torch.cuda.MemPool()
        session.pools.append(pool)
        graph.capture_begin(pool=pool.id)
        try:
            yield
        finally:
            graph.capture_end()


def queued_batches(call, samples, calls, events=None):
    """Reuse boundary events, synchronizing only after the final sample."""
    import torch
    if events is None:
        events = [torch.cuda.Event(enable_timing=True) for _ in range(samples + 1)]
    events[0].record()
    for i in range(samples):
        for _ in range(calls):
            call()
        events[i + 1].record()
    events[samples].synchronize()
    return [events[i].elapsed_time(events[i + 1]) / calls for i in range(samples)]


def error_metrics(actual, expected, *, rms=False):
    """Reduce on device and read all validation scalars in a single transfer."""
    import torch
    rows = []
    for value, ref in zip(actual, expected, strict=True):
        delta = value.detach().float() - ref.float()
        row = [value.isfinite().all(), delta.norm() / ref.float().norm().clamp_min(1e-12),
               delta.abs().max()]
        if rms:
            row.extend((delta.square().mean().sqrt(), ref.float().square().mean().sqrt()))
        rows.extend(row)
    return torch.stack(rows).view(len(actual), -1).tolist()


def measure_cuda_batches(call, *, samples, calls_per_sample, device=None,
                         min_batch_ms=2.0, max_calls=4096, queued=True):
    """Amortize event/host jitter without changing the requested sample count.

    Calibration is excluded from timings. This preserves host-launch semantics:
    it does not silently substitute a CUDA graph. Actual repetition counts are
    returned for provenance and the existing stationarity gates still apply.
    """
    import torch
    if samples < 1 or calls_per_sample < 1 or min_batch_ms <= 0:
        raise ValueError("measurement counts and batch duration must be positive")
    calls = calls_per_sample
    with torch.cuda.device(device):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(samples + 1 if queued else 2)]

        def batch(count):
            start, end = events[:2]
            start.record()
            for _ in range(count):
                call()
            end.record()
            end.synchronize()
            return float(start.elapsed_time(end))

        for _ in range(5):
            elapsed = batch(calls)
            if elapsed >= min_batch_ms or calls >= max_calls:
                break
            calls = min(max_calls, max(calls*2, math.ceil(calls*min_batch_ms/max(elapsed, 1e-6))))
        # The calibration has warmed the actual selected launch sequence.
        if queued:
            timings = queued_batches(call, samples, calls, events)
        else:
            timings = [batch(calls)/calls for _ in range(samples)]
    return timings, dict(timing_batch_revision=1, queued=queued, requested_calls_per_sample=calls_per_sample,
                        actual_calls_per_sample=calls, min_batch_ms=min_batch_ms)


def measure_graph_batches(graph, *, samples, calls_per_sample, device, min_batch_ms=2.0,
                          steps_per_replay=1, settle_contender=False):
    """Retry a short noisy replay series at most twice, retaining rejected data."""
    session = _session.get()
    screen = None
    if (session is not None and samples >= 5 and 0 < session.incumbent_ms < math.inf):
        times, batch = measure_cuda_batches(graph.replay, samples=3, device=device,
            calls_per_sample=math.ceil(calls_per_sample/steps_per_replay),
            min_batch_ms=2., queued=True)
        values = [ms/steps_per_replay for ms in times]
        quality = runtime_timing_metadata(values)
        screen = {**batch, **quality, "timings_ms": values, "incumbent_ms": session.incumbent_ms,
                  "captured_steps_per_replay": steps_per_replay, "timing_batch_revision": 2,
                  "requested_calls_per_sample": calls_per_sample,
                  "actual_calls_per_sample": batch["actual_calls_per_sample"] * steps_per_replay}
        # Only a stable and uniformly slow screen can eliminate a candidate.
        # A single promising measurement is enough to request full timing.
        if (quality["sampling"]["collection"]["stationary"]
                and min(values) > 1.05 * session.incumbent_ms):
            import torch
            session.device = torch.cuda.current_device()
            session.last_end = time.monotonic()
            return values, {**screen, "screen_only": True, "rejected_batches": []}
        if settle_contender:
            # A short hot probe can be internally stable at a transient boost
            # clock. Settle before either scored series, retaining the probe.
            from .preparation_runtime import _warm_measurement_graph
            session.last_end = None
            screen["contender_warmup"] = _warm_measurement_graph(graph)
        min_batch_ms = max(4., min_batch_ms)
    rejected = []
    for factor in (1, 4, 16):
        times, batch = measure_cuda_batches(graph.replay, samples=samples, device=device,
            calls_per_sample=math.ceil(calls_per_sample/steps_per_replay),
            min_batch_ms=min_batch_ms*factor, queued=True)
        values = [ms/steps_per_replay for ms in times]
        replays = batch["actual_calls_per_sample"]
        batch.update(timing_batch_revision=2, requested_calls_per_sample=calls_per_sample,
                     actual_calls_per_sample=replays*steps_per_replay,
                     captured_steps_per_replay=steps_per_replay, queued=True)
        quality = runtime_timing_metadata(values)
        collection = quality["sampling"]["collection"]
        if (collection["stationary"] or factor == 16 or samples < 3
                or collection["quality"].get("reason") == "invalid_timing_samples"
                or replays >= 4096):
            break
        rejected.append(dict(**batch, timings_ms=values, quality=collection["quality"]))
    session = _session.get()
    if session is not None:
        import torch
        session.device = torch.cuda.current_device()
        session.last_end = time.monotonic() if collection['stationary'] else None
    return values, {**batch, **quality, "rejected_batches": rejected,
                    **({"screen": screen} if screen is not None else {})}


def runtime_timing_metadata(timings):
    """Use the calibrated harness's existing limits without extra GPU samples.

    An unstable sample set remains raw evidence, not a numerical failure.
    Promotion consumes the explicit stationarity flag; fewer than three
    samples cannot establish stability. No retries or threshold relaxation.
    """
    from ..prequant_experiments import BenchmarkProtocol
    values=list(timings)
    finite=all(math.isfinite(v) and v>0 for v in values)
    if not finite or not values:
        quality=dict(stationary=False,reason='invalid_timing_samples')
    else:
        quality=BenchmarkProtocol(samples=len(values)).timing_quality(values,requested_samples=len(values))
        if len(values)<3:
            quality=dict(quality,stationary=False,reason='insufficient_timing_samples')
    return dict(sampling=dict(actual_samples=len(values),collection=dict(
        stationary=quality['stationary'],quality=quality)),runtime_timing_quality_revision=1)


def measure_forward_graph(call, output, policy):
    """Time validated, allocation-free forward launches in a caller-style graph."""
    import time
    import torch

    # Poison the buffer so a missing graph write cannot reuse a warmup result.
    with torch.cuda.device(output.device):
        reference = output.clone()
        output.fill_(float("nan"))
        steps = min(4, policy.calls_per_sample)
        started = time.monotonic()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(steps):
                call()
        graph.replay()
        if not torch.equal(reference, output):
            return None
        capture_ms = (time.monotonic() - started) * 1000
        timings, metadata = measure_graph_batches(
            graph, samples=policy.samples, calls_per_sample=policy.calls_per_sample,
            device=output.device, steps_per_replay=steps,
        )
    return timings, {**metadata, "measurement_mode": "cuda_graph", "graph_capture_ms": capture_ms}
