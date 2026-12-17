"""Interleaved timing order and precision boundaries without a live GPU."""

from types import SimpleNamespace

import pytest

from rtx.autotune import mxfp8_attention as mx


def test_comparison_order(monkeypatch):
    calls = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 1.0 if calls[-1] == "B" else 2.0

    monkeypatch.setattr(mx.torch.cuda, "Event", Event)
    monkeypatch.setattr(mx.time, "sleep", lambda seconds: calls.append(seconds))
    a, b = (SimpleNamespace(replay=lambda n=name: calls.append(n)) for name in "AB")
    result = mx.compare(a, b, repeats=1)
    assert calls == [*"ABBABAAB", 4.0, *"BAABABBA", 4.0, *"BAABABBA", 4.0, *"ABBABAAB"]
    assert len(result["pauses_s"]) == 3
    assert result["block_speedups"] == [2.0] * 4
    assert result["paired_speedup"] == 2.0
    assert result["median_us"] == {"A": 2000.0, "B": 1000.0}


def test_no_one_block_promotion():
    assert mx.choose({1: {"paired_speedup": 1.18, "block_speedups": [0.97, 1.3]}}) == 0
    assert mx.choose({1: {"paired_speedup": 1.20, "block_speedups": [1.2, 1.3, 0.97, 1.2]}}) == 0


def test_tuning_cache_isolates_lengths_and_recipe(monkeypatch, tmp_path):
    from rtx.autotune.winners import DeviceFingerprint

    monkeypatch.setattr(mx.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        DeviceFingerprint, "current", lambda device: SimpleNamespace(identifier="test")
    )
    trials = []

    def evaluate(i):
        trials.append(i)
        return {"paired_speedup": 1.03, "block_speedups": [1.04, 1.02, 1.02, 1.04]}

    def tune(lengths, recipe):
        return mx.tune(
            lengths=lengths,
            heads=8,
            kv_heads=2,
            width=64,
            recipe=recipe,
            evaluate=evaluate,
            root=tmp_path,
            budget=2,
        )

    assert tune((512, 1024), "mx_square_decoded")[0] == 8
    assert tune((512, 1024), "mx_square_decoded") == (8, {})
    assert tune((768, 768), "mx_square_decoded")[0] == 8
    assert tune((768, 768), "mx_square_decoded_compact")[0] == 8
    with pytest.raises(ValueError, match="fixed decoded"):
        tune((768, 768), "mx_square_half")
    assert trials == [8, 8, 8]


def test_layout_candidate_respects_budget_and_segmentation():
    assert mx._candidates((0, 33, 511) * 8, 8, 2, 128, 4, causal=False) == (8, 6, 1)
    assert mx._candidates((1024,) * 16, 12, 12, 64, 4) == (1, 2, 3)
    assert mx._candidates((8192,) * 4, 8, 8, 128, 3) == (8, 6)
    assert mx._candidates((4096,) * 8, 8, 8, 128, 4) == (8, 6, 1)
    assert mx._candidates((1024,) * 32, 8, 8, 128, 2) == (8,)
    assert mx._candidates((4096, 4000) * 4, 8, 8, 128, 4) == (8, 6, 1)
    assert mx._candidates((1024,) * 32, 8, 2, 64, 4) == (8, 1, 2)

    assert mx._candidates((1024,) * 16, 8, 2, 64, 4, compact=True) == (8, 6, 1)


def test_sparse_schedule_id_can_be_cached_with_two_trials(monkeypatch, tmp_path):
    from rtx.autotune.winners import DeviceFingerprint

    monkeypatch.setattr(mx.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(DeviceFingerprint, "current", lambda device: SimpleNamespace(identifier="test"))
    trials = []

    def evaluate(i):
        trials.append(i)
        return {"paired_speedup": 1.03, "block_speedups": [1.03] * 4}

    args = dict(lengths=(1024,) * 32, heads=8, kv_heads=8, width=128, recipe="mx_square_decoded",
                evaluate=evaluate, root=tmp_path, budget=2)
    assert mx.tune(**args)[0] == 8
    assert mx.tune(**args) == (8, {})
    assert trials == [8]
