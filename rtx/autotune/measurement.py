"""Timing-quality annotations shared by low-overhead runtime evaluators."""
import math


def measure_cuda_batches(call, *, samples, calls_per_sample, device=None,
                         min_batch_ms=2.0, max_calls=4096, queued=False):
    """Amortize event/host jitter without changing the requested sample count.

    Calibration is excluded from timings. This preserves host-launch semantics:
    it does not silently substitute a CUDA graph. Actual repetition counts are
    returned for provenance and the existing stationarity gates still apply.
    """
    import torch
    if samples < 1 or calls_per_sample < 1 or min_batch_ms <= 0:
        raise ValueError("measurement counts and batch duration must be positive")
    calls = calls_per_sample
    def batch(count):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            call()
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end))
    with torch.cuda.device(device):
        for _ in range(5):
            elapsed = batch(calls)
            if elapsed >= min_batch_ms or calls >= max_calls:
                break
            calls = min(max_calls, max(calls*2, math.ceil(calls*min_batch_ms/max(elapsed, 1e-6))))
        # The calibration has warmed the actual selected launch sequence.
        if queued:
            # For a captured graph, queue the entire sample series before
            # waiting. Per-sample host round trips can idle a WDDM stream.
            events = [torch.cuda.Event(enable_timing=True) for _ in range(samples+1)]
            events[0].record()
            for i in range(samples):
                for _ in range(calls):
                    call()
                events[i+1].record()
            events[-1].synchronize()
            timings = [a.elapsed_time(b)/calls for a,b in zip(events,events[1:])]
        else:
            timings = [batch(calls)/calls for _ in range(samples)]
    return timings, dict(timing_batch_revision=1, requested_calls_per_sample=calls_per_sample,
                        actual_calls_per_sample=calls, min_batch_ms=min_batch_ms)


def measure_graph_batches(graph, *, samples, calls_per_sample, device, min_batch_ms=2.0,
                          steps_per_replay=1):
    """Retry a short noisy replay series at most twice, retaining rejected data."""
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
    return values, {**batch, **quality, "rejected_batches": rejected}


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
