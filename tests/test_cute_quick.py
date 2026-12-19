"""Budget and validation checks for the cheap packed attention opening."""

from dataclasses import replace

from rtx.autotune import AutotunePolicy
from rtx.autotune import _cute_panels as tuner


def test_quick_search_requalifies_hints_and_stops(monkeypatch):
    plans = tuner.candidates(False, 64, causal=True)
    plans = (plans[1], plans[0], *plans[2:])
    seen = []

    def measure(examples, choices, policy, *, workspace):
        i = choices[1]
        seen.append(i)
        timing = {"median_us": {"A": 100, "B": 104}, "block_speedups": [0.96] * 4}
        return 0, {i: [{"weight": 1, "timing": timing}]}

    monkeypatch.setattr(tuner.attention_plans, "measure", measure)
    policy = AutotunePolicy.preset("quick")

    def run(policy, hint=None):
        seen.clear()
        winner, _ = tuner._search([], plans, policy, 64, False, False, 8, True, 8, 4096, 0, False, hint=hint)
        assert winner == 0

    run(policy)
    assert len(seen) == 2 and plans[seen[0]].forward == 19
    run(policy, plans[4])
    assert len(seen) == 2 and seen[0] == 4
    run(replace(policy, cache_behavior="refine"))
    assert len(set(seen)) == 7


def test_native_search_only_groups_queries_within_one_kv_head():
    from rtx import _mxfp8_cute as mx

    for hq in (4, 8, 12, 16, 24, 32):
        for hk in range(1, hq + 1):
            if hq % hk:
                continue
            plans = tuner.candidates(False, hq=hq, hk=hk, batch=16, bound=512, causal=True)
            assert plans[1] == mx.native_plan(64, False, hq=hq, hk=hk, batch=16, bound=512, causal=True)
            assert all(hq % (hk * mx.BWD[p.backward].group) == 0 for p in plans if p.backward)


def test_refine_native_gqa_when_grouped_backward_wins(monkeypatch):
    # The first neighbor wins on 16:4 D128. Its two-axis variants aren't
    # necessarily in this geometry's finite candidate list.
    plans = tuner.candidates(False, 128, hq=16, hk=4, causal=True, batch=4, bound=2048)[1:]
    grouped = plans.index(plans[0]._replace(backward=20))
    seen = []
    workspaces = []

    def measure(examples, choices, policy, *, workspace):
        workspaces.append(workspace)
        index = choices[1]
        seen.append(index)
        time_us = 80 if index == grouped else 101
        timing = {"median_us": {"A": 100, "B": time_us}, "block_speedups": [100 / time_us] * 4}
        return 0, {index: [{"weight": 1, "timing": timing}]}

    monkeypatch.setattr(tuner.attention_plans, "measure", measure)
    policy = AutotunePolicy.preset("quick", max_trials=12, cache_behavior="refine")
    winner, _ = tuner._search([], plans, policy, 128, False, False, 4, True, 4, 2048, 0, True, hq=16)
    assert winner == grouped
    assert 0 not in seen
    assert len(set(seen)) == len(seen) == 11
    assert all(w is workspaces[0] for w in workspaces)

    seen.clear()
    quick = AutotunePolicy.preset("quick")
    winner, _ = tuner._search([], plans, quick, 128, False, False, 4, True, 4, 2048, 0, True, hq=16)
    assert winner == grouped
    assert seen[0] == grouped
    assert len(seen) == 3
    assert workspaces[-1] is not workspaces[0]
