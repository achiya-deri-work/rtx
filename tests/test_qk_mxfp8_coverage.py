"""CPU checks for the projected attention workload survey."""

from pathlib import Path
from types import SimpleNamespace


def test_shared_rounds(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import coverage_mxfp8_projected as survey

    calls = []
    controls = ["previous", "fa2", "fa4"]
    graphs = {arm: SimpleNamespace(replay=lambda name=arm: calls.append(name))
              for arm in [*controls, "candidate"]}

    def event(*, enable_timing):
        assert enable_timing
        return SimpleNamespace(record=lambda: None, synchronize=lambda: None,
                               elapsed_time=lambda end: 1 if calls[-1] == "candidate" else 2)

    monkeypatch.setattr(survey.torch.cuda, "Event", event)
    monkeypatch.setattr(survey.time, "sleep", calls.append)
    results, pauses = survey.time_pairs(graphs, "candidate", controls, lambda: calls.append("check"))
    expected = []
    for i, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        if i:
            expected.append(4)
        expected.append("check")
        for arm in (controls[::-1] if i in (1, 2) else controls):
            expected.extend(arm if letter == "A" else "candidate" for letter in order)
    assert calls == expected
    assert len(pauses) == 3
    assert list(results) == controls
    assert all(data["block_speedups"] == [2.] * 4 for data in results.values())


def test_matched_lengths(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import coverage_mxfp8_projected as survey

    for layout in ("mha128", "gqa64"):
        cases = [survey.CASES[f"{layout}_{key}"] for key in ("1024", "mixed", "skew")]
        assert all(len(c.q_lengths) == 16 and c.q_lengths == c.k_lengths for c in cases)
        assert all(sum(c.q_lengths) == 16384 for c in cases)
        pairs = [sum(n * (n + 1) // 2 for n in c.q_lengths) for c in cases]
        assert pairs[0] < pairs[1] < pairs[2]


def test_large_validation_buffers(monkeypatch):
    import pytest
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import coverage_mxfp8_projected as survey

    # Cross the chunk threshold by one row. Only the tail has a difference.
    ref = torch.ones(24577, 1024, dtype=torch.bfloat16)
    out = ref.clone()
    out[-1] = 3.
    delta, absolute = survey.differences({"dq": out}, {"dq": ref})
    assert delta["dq"] == pytest.approx(2 / (len(ref) ** .5))
    assert absolute["dq"] == 2.
    out[-1, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Nonfinite dq"):
        survey.differences({"dq": out}, {"dq": ref})
