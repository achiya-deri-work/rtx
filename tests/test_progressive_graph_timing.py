"""Timing policy checks with a deterministic CUDA event clock."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from rtx.autotune import measurement as timing
from rtx.autotune.confirmation import confirm_finalists
from rtx.autotune.interleaved import launch_order, remember_candidate, retain_graph
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.preparation_runtime import _warm_measurement_graph


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(ms=0., waits=0, events=0, stream=SimpleNamespace(device=0))

    class Event:
        def __init__(self, **kwargs):
            state.events += 1

        def record(self):
            self.start = state.ms

        def elapsed_time(self, other):
            return other.start - self.start

        def synchronize(self):
            state.waits += 1

    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: state.stream)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (8 << 30, 12 << 30))
    return state


def graph(clock, cost):
    def replay():
        clock.ms += cost
    return SimpleNamespace(replay=replay)


def test_queued_events_are_reused_across_pilots(clock):
    times, data = timing.measure_cuda_batches(graph(clock, 1.).replay, samples=5,
                                              calls_per_sample=1, min_batch_ms=4.)
    assert data['queued'] and times == [1.] * 5
    assert clock.events == 6 and clock.waits == 3  # two pilots and one series


def test_hot_warmup_is_local_and_restores_full_target_on_drift(clock, monkeypatch):
    now = [1.]
    monkeypatch.setattr(timing.time, 'monotonic', lambda: now[0])
    g = graph(clock, 1.)
    with timing.timing_session('balanced_routing'):
        assert _warm_measurement_graph(g)['warmup_replays'] == 200
        timing.measure_graph_batches(g, samples=5, calls_per_sample=3, device=0)
        assert _warm_measurement_graph(g)['warmup_replays'] == 20
        with timing.timing_session('balanced_routing'):
            assert _warm_measurement_graph(g)['warmup_replays'] == 200
        with monkeypatch.context() as m:
            m.setattr(timing, 'queued_batches', lambda *args: [1., 1.03])
            assert _warm_measurement_graph(g)['warmup_replays'] == 200
        now[0] += .26
        assert _warm_measurement_graph(g)['warmup_replays'] == 200
    assert _warm_measurement_graph(g)['warmup_replays'] == 200


def test_screen_cannot_win_or_leak_into_confirmation(clock):
    def measure(ms):
        return timing.measure_graph_batches(graph(clock, ms), samples=5, calls_per_sample=6,
                                            steps_per_replay=2, device=0)
    with timing.timing_session('mxfp8_balanced_experts'):
        with timing.screen_against(1.):
            times, meta = measure(3.)
            assert times == [1.5] * 3 and meta['actual_calls_per_sample'] == 6
            outcome = TrialOutcome('ok', 1.5, times, metadata=meta)
            assert outcome.successful and not outcome.timing_eligible
            assert not TrialOutcome.from_dict(outcome.as_dict()).timing_eligible
            times, meta = measure(2.)
            assert len(times) == 5 and meta['min_batch_ms'] == 4.
            assert meta['screen']['timings_ms'] == [1.] * 3
        times, meta = measure(3.)
        assert len(times) == 5 and 'screen' not in meta and 'screen_only' not in meta


@pytest.mark.parametrize('values', [[1.2, 1.2, 1.9], [1.04, 1.06, 1.06]])
def test_noise_or_a_promising_sample_triggers_full_timing(clock, monkeypatch, values):
    calls = iter([values, [1.] * 5])
    monkeypatch.setattr(timing, 'measure_cuda_batches', lambda *a, **kw:
                        (next(calls), dict(actual_calls_per_sample=1)))
    with timing.timing_session('balanced_routing'), timing.screen_against(1.):
        times, meta = timing.measure_graph_batches(graph(clock, 1.), samples=5, calls_per_sample=1, device=0)
    assert times == [1.] * 5 and meta['screen']['timings_ms'] == values


def test_interleaved_normalization_and_post_replay_failure(clock):
    assert ''.join(launch_order('AB', 5)) == 'ABBABAABBAABABBA'
    calls = []
    def evaluate(key):
        calls.append(key)
        def validate():
            if key == 'C':
                raise AssertionError('nonfinite gradient')
        assert retain_graph(graph(clock, {'A': 4., 'B': 2., 'C': 1.}[key]), (), validate)
        return TrialOutcome('ok', 1., [1.] * 5, metadata=dict(
            actual_calls_per_sample=6, captured_steps_per_replay=2))
    d = confirm_finalists(evaluate, {k:k for k in 'ABC'}, rounds=2, interleave=True)
    assert len(calls) == 3 and clock.waits == 1
    assert d['invalid'] == ['C'] and d['winner'] == 'B'
    for r in d['rounds']:
        assert r['outcomes']['A']['outcome']['timings_ms'] == [2.] * 8
        assert r['outcomes']['B']['outcome']['timings_ms'] == [1.] * 8


def test_cache_is_bounded_and_never_substitutes_search_scores(clock, monkeypatch):
    cache = {}
    for k in range(5):
        plan = SimpleNamespace(graph=graph(clock, 5-k), stream=clock.stream, check=None)
        ref = TrialOutcome('ok', 1., [1.] * 5, metadata=dict(
            actual_calls_per_sample=1, captured_steps_per_replay=1))
        remember_candidate(cache, SimpleNamespace(config_id=k, outcome=ref, score=5-k), [plan], ref, 0)
    assert set(cache) == {0, 3, 4}
    d = confirm_finalists(lambda _: pytest.fail('recaptured'), {k:k for k in cache},
                          rounds=2, interleave=True, graph_cache=cache)
    assert d['winner'] == 4
    assert d['rounds'][0]['outcomes'][0]['outcome']['median_ms'] == 5.
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda _: (1 << 30, 12 << 30))
    remember_candidate(cache, SimpleNamespace(config_id=5, outcome=ref, score=1.), [plan], ref, 0)
    assert not cache


def test_unavailable_capture_uses_each_serial_evaluation_once(clock):
    calls = []
    def evaluate(k):
        calls.append(k)
        return TrialOutcome('ok', 1., [1.] * 5)
    d = confirm_finalists(evaluate, {k:k for k in 'AB'}, rounds=2, interleave=True)
    assert calls[:2] == calls[2:][::-1] and len(calls) == 4 and d['status'] == 'complete'


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_retired_captures_release_private_pools():
    # Exercise RTX's capture lifetime hooks as well as PyTorch's pool owner.
    from rtx._resources import install_graph_resource_tracking
    install_graph_resource_tracking()
    stream = torch.cuda.Stream()
    def one():
        g = torch.cuda.CUDAGraph()
        with timing.capture_graph(g, stream):
            output = torch.ones(8 << 20, device='cuda')
        with torch.cuda.stream(stream):
            g.replay()
        stream.synchronize()
        assert output[0].item() == 1.
    with timing.timing_session('mxfp8_balanced_experts'):
        one()
        baseline = torch.cuda.memory_reserved()
        for _ in range(10):
            one()
        assert torch.cuda.memory_reserved() - baseline < 64 << 20


def test_confirmation_reuses_capture_with_fresh_samples_and_validation(clock):
    from rtx.autotune.interleaved import repeat_measurement
    checks = []
    plan = SimpleNamespace(graph=graph(clock, 2.), stream=clock.stream,
                           check=lambda: checks.append(True))
    ref = TrialOutcome("ok", .5, [.5] * 5, metadata=dict(
        requested_calls_per_sample=2, captured_steps_per_replay=2,
        min_batch_ms=2., actual_calls_per_sample=2))
    repeat = repeat_measurement(plan, ref)
    assert checks and repeat.timings_ms == [1.] * 5 and ref.timings_ms == [.5] * 5
    assert repeat.metadata["search_graph_reused"] and repeat.metadata["min_batch_ms"] == 4.
    def fail():
        raise AssertionError("gradient mismatch")
    plan.check = fail
    assert repeat_measurement(plan, ref).status == "correctness_error"


def test_screen_only_is_never_a_cached_winner_or_a_confirmed_finalist():
    from rtx.autotune.first_hit import FirstHitPolicy, tune_first_hit, retrieve_candidates
    from rtx.autotune.store import InMemoryTuningStore
    from tests.test_autotune_coverage import adapter
    screen = TrialOutcome("ok", .25, [.25] * 3, metadata={"screen_only": True})
    valid = TrialOutcome("ok", 1., [1.] * 5)
    d = confirm_finalists(lambda c: c, {"slow":valid, "fast":screen}, rounds=2)
    assert d["winner"] == "slow"
    a = adapter()
    store = InMemoryTuningStore()
    a.evaluator = lambda _: screen
    with pytest.raises(RuntimeError, match="no successful"):
        tune_first_hit(a, store, [a.initial_config],
                       policy=FirstHitPolicy(max_trials=1, confirmation_repeats=0), progress=None)
    assert not retrieve_candidates(a, store.records())
    a.evaluator = lambda _: valid
    assert tune_first_hit(a, store, [a.initial_config], progress=None).median_ms == 1.


def test_short_warmup_only_settles_competitive_screens(clock):
    def measure(ms):
        return timing.measure_graph_batches(graph(clock, ms), samples=5, calls_per_sample=1,
                                            device=0, settle_contender=True)

    with timing.timing_session('mxfp8_recompute_mlp'):
        with timing.screen_against(1.):
            times, meta = measure(1.5)
            assert len(times) == 3 and 'contender_warmup' not in meta
            times, meta = measure(1.)
            assert len(times) == 5
            assert meta['screen']['contender_warmup']['warmup_replays'] == 200
        _, meta = measure(1.)
        assert 'screen' not in meta
