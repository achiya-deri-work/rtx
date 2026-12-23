"""Short-lived CUDA graph ownership for paired finalist confirmation."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import statistics
import time

from .measurement import runtime_timing_metadata
from .outcomes import TrialOutcome, raise_if_fatal_device_context_error


@dataclass
class _Replay:
    graph: object
    stream: object
    keepalive: object
    check: object


_collect = ContextVar("rtx_finalist_capture", default=None)


@contextmanager
def collect_capture(enabled):
    """Never let a nested tuner register a graph in its parent."""
    captures = [] if enabled else None
    token = _collect.set(captures)
    try:
        yield captures
    finally:
        _collect.reset(token)


def remember_candidate(cache, observation, captures, reference, initial_id, *, stable=False):
    """Keep the anchor and fastest challengers only until the search returns."""
    if reference.metadata.get("direct_screen"):
        return
    if not captures or len(captures) != 1 or not observation.outcome.timing_eligible:
        return
    import torch
    free, total = torch.cuda.mem_get_info(captures[0].stream.device)
    if free < max(total // 3, 2 << 30):
        cache.clear()
        return
    cache[observation.config_id] = (captures[0], reference, observation.score)
    if len(cache) > 3 and stable:
        from ._stable import challengers
        keep = challengers({k: v[2] for k, v in cache.items()}, initial_id)
        for cid in list(cache):
            if cid != initial_id and cid not in keep:
                del cache[cid]
    elif len(cache) > 3:
        del cache[max((k for k in cache if k != initial_id), key=lambda k: cache[k][2])]


def retain_graph(graph, keepalive, check=None):
    """Transfer a validated capture to the current bounded search or comparison."""
    captures = _collect.get()
    if captures is None:
        return False
    import torch
    captures.append(_Replay(graph, torch.cuda.current_stream(), keepalive, check))
    return True


def repeat_measurement(plan, reference):
    """Repeat a complete timed series on the validated capture, never its score."""
    import torch
    from .measurement import measure_graph_batches
    from .preparation_runtime import _warm_measurement_graph

    meta = reference.metadata
    with torch.cuda.stream(plan.stream):
        warmup = _warm_measurement_graph(plan.graph)
        values, info = measure_graph_batches(
            plan.graph, samples=len(reference.timings_ms),
            calls_per_sample=meta['requested_calls_per_sample'],
            device=plan.stream.device, steps_per_replay=meta['captured_steps_per_replay'],
            min_batch_ms=max(4., meta['min_batch_ms']))
        if plan.check is not None:
            try:
                info['validation_after_replay'] = plan.check()
            except AssertionError as exc:
                return TrialOutcome('correctness_error', error=str(exc))
    return replace(reference, median_ms=statistics.median(values), timings_ms=values,
                   compile_ms=0., metadata={**meta, **info, 'graph_warmup': warmup,
                                            'search_graph_reused': True})


def launch_order(order, samples):
    """Equal positions and their reverses, also for three finalists."""
    first = list(order)
    reverse = first[::-1]
    block = first + reverse + reverse + first
    return (block + block[::-1]) * ((samples + 7) // 8)


def _measure(order, plans, references, *, reused=False):
    import torch
    samples = max(len(o.timings_ms) for o in references.values())
    # Reverse both the orientation and the order of each mini-block.
    first = launch_order(order, samples)
    second = launch_order(order[::-1], samples)
    launches = first + second
    steps = {k: o.metadata['actual_calls_per_sample'] for k, o in references.items()}
    repeats = {k: steps[k] // o.metadata['captured_steps_per_replay'] for k, o in references.items()}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(launches) + 1)]
    with torch.cuda.stream(plans[order[0]].stream):
        if reused:
            from .preparation_runtime import _warm_measurement_graph
            _warm_measurement_graph(plans[order[0]].graph)
        # Pre-record lazy events outside the timed region.
        for event in events:
            event.record()
        for key in order:
            plans[key].graph.replay()
        events[0].record()
        for i, key in enumerate(launches):
            for _ in range(repeats[key]):
                plans[key].graph.replay()
            events[i + 1].record()
        events[-1].synchronize()
        checks = {}
        for k, plan in plans.items():
            if plan.check is not None:
                try:
                    checks[k] = plan.check()
                except AssertionError as exc:
                    checks[k] = TrialOutcome('correctness_error', error=str(exc))
    rounds = []
    for start, sequence in ((0, first), (len(first), second)):
        timings = {k: [] for k in order}
        for i, key in enumerate(sequence, start):
            timings[key].append(events[i].elapsed_time(events[i + 1]) / steps[key])
        row = {}
        for k, values in timings.items():
            if isinstance(checks.get(k), TrialOutcome):
                row[k] = checks[k]
                continue
            ref = references[k]
            meta = {**ref.metadata, **runtime_timing_metadata(values),
                    'interleaved_order': sequence, 'preparation_ms': ref.median_ms,
                    'search_graph_reused': reused}
            if k in checks:
                meta['validation_after_replay'] = checks[k]
            row[k] = replace(ref, timings_ms=values, median_ms=statistics.median(values),
                             compile_ms=0., metadata=meta)
        rounds.append(row)
    return rounds


def prepare_pair(evaluate, finalists, order, cache):
    """Keep up to three validated graphs for this round pair only.

    When ownership, headroom or stability is uncertain, consume the ordinary
    evaluations already made in their original order, then proceed serially.
    """
    import torch
    if cache and all(k in cache for k in order):
        plans = {k: cache[k][0] for k in order}
        if all(p.stream == plans[order[0]].stream for p in plans.values()):
            started = time.monotonic()
            refs = {k: cache[k][1] for k in order}
            rows = _measure(order, plans, refs, reused=True)
            return rows, {}, time.monotonic() - started
    # A partial cache must never make old search timings appear in a round.
    if cache:
        cache.clear()
    plans = {}
    references = {}
    elapsed = {}
    stream = None
    for key in order:
        if plans:
            free, total = torch.cuda.mem_get_info(stream.device)
            if free < max(total // 4, 2 << 30):
                break
        started = time.monotonic()
        try:
            with collect_capture(True) as captures:
                ref = evaluate(finalists[key])
        except Exception as exc:
            raise_if_fatal_device_context_error(exc)
            ref = TrialOutcome('runtime_error', error=str(exc)[:4000])
        elapsed[key] = time.monotonic() - started
        references[key] = ref
        if ref.error:
            raise_if_fatal_device_context_error(ref.error)
        if not ref.timing_eligible or len(captures) != 1:
            break
        plan = captures[0]
        if stream is not None and plan.stream != stream:
            break
        stream = plan.stream
        plans[key] = plan
    if len(plans) != len(order):
        return [references, {}], elapsed, 0.
    started = time.monotonic()
    rows = _measure(order, plans, references)
    return rows, elapsed, time.monotonic() - started
