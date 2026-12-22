"""CPU contracts for the optional whole-block tuner."""

from dataclasses import replace

import pytest
import torch

import rtx
from rtx.autotune import attention_plans
from rtx.autotune import transformer as block
from rtx.autotune.winners import RuntimeWinnerKey
from rtx.kernels.mxfp8 import MXFP8Problem


def test_budget_independent_of_component_effort():
    policy = rtx.AutotunePolicy.preset("balanced", allow_bf16_dw=False)
    p = replace(
        policy,
        allow_saved_mxfp8=True,
        allow_residual_fusion=True,
        max_extra_saved_bytes=128 << 20,
    )
    assert p.evidence_contract() == policy.evidence_contract()
    assert not p.allow_saved_moe and not p.allow_bf16_dw
    assert block._saved_cost(1, 33, 1) == 66
    small = block._saved_cost(2048, 1536, 8)
    large = block._saved_cost(8192, 2816, 12)
    assert small == 25952256 and large == 285474816
    assert list(block._recipes(policy, small)) == ["recompute"]
    assert list(block._recipes(replace(p, allow_saved_mxfp8=False), small)) == [
        "recompute",
        "fused",
    ]
    assert list(block._recipes(p, large)) == ["recompute", "fused"]
    assert list(block._recipes(replace(p, max_extra_saved_bytes=small), small)) == [
        "recompute",
        "mxfp8",
        "fused",
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_extra_saved_bytes": -1},
        {"max_extra_saved_bytes": True},
        {"max_extra_saved_bytes": 3.2},
        {"allow_saved_mxfp8": 1},
        {"allow_residual_fusion": None},
    ],
)
def test_strict_policy(kwargs):
    with pytest.raises(ValueError):
        rtx.AutotunePolicy.preset("quick", **kwargs)


def test_coordinates_revisit_neighbors_after_promotion():
    seen = []

    def trial(best, pair):
        assert sum(a != b for a, b in zip(best, pair)) == 1
        assert pair not in seen
        seen.append(pair)
        return pair in ((0, 1), (1, 1), (1, 2))

    assert block._coordinates(3, 3, 12, trial) == (1, 2)
    assert seen[:4] == [(0, 1), (0, 2), (1, 1), (2, 1)]
    assert (0, 0) not in seen
    seen.clear()
    assert block._coordinates(3, 9, 2, trial) == (0, 1)
    assert len(seen) == 2


def test_small_gain_needs_consistency():
    good = {
        "median_us": {"A": 100, "B": 99},
        "paired_speedup": 1.01,
        "block_speedups": [1.01] * 4,
    }
    assert block._consistent(good, 0.005)
    assert not block._consistent(good, 0.02)
    for last in [float("nan"), 0.999, 1.0, float("inf")]:
        assert not block._consistent(
            {**good, "block_speedups": [1.02] * 3 + [last]}, 0.005
        )


def test_attention_shortlist_cold_warm_and_illegal(monkeypatch, tmp_path):
    key = RuntimeWinnerKey("test", MXFP8Problem(128, 128, 128), "hot", "fake", 1)
    monkeypatch.setattr(attention_plans, "runtime_winner_key", lambda *a, **kw: key)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []

    def evaluate():
        calls.append(1)
        return 1, {
            i: [{"weight": 1, "timing": {"median_us": {"B": v}}}]
            for i, v in enumerate([10, 9, 7, 2, 8, 1])
        }

    for _ in range(2):
        others = []
        assert (
            attention_plans.select(
                "test",
                (128, 128, 128),
                (),
                1,
                (0, 1, 2, 3, 4),
                rtx.AutotunePolicy.preset("quick"),
                tmp_path,
                evaluate,
                shortlist=others,
            )
            == 1
        )
        assert others == [3, 2]
    assert len(calls) == 1


def test_search_compares_against_original_and_charges_depth(monkeypatch):
    p = rtx.AutotunePolicy.preset(
        "quick", max_extra_saved_bytes=80, allow_saved_mxfp8=True
    )
    x = torch.ones(2, 3)
    out = torch.zeros_like(x)

    class Graph:
        def __init__(self, index):
            self.index = index

        def replay(self):
            pass

    def capture(plan, value, *args):
        assert value.data_ptr() != x.data_ptr()
        error = [0, 0, 0.02, 0.005, 0][plan.warps]
        size = [100, 111, 100, 110, 101][plan.warps]
        return Graph(plan.warps), (x + error, out), size

    def compare(base, other, **kwargs):
        assert other.index in (3, 4)
        return {
            "median_us": {"A": 100, "B": 94},
            "paired_speedup": 1.06,
            "block_speedups": [1.06] * 4,
        }

    monkeypatch.setattr(block, "_capture", capture)
    monkeypatch.setattr(block, "compare", compare)
    best, cost, report = block._search(
        lambda pair: block._FFN(
            "mxfp8" if pair[1] == 4 else "recompute", warps=pair[1]
        ),
        (1, 5),
        x,
        (),
        {},
        8,
        64,
        p,
        12,
    )
    assert best == (0, 4) and cost == 64
    assert [r.get("reject") for r in report["trials"]] == [
        "memory",
        "numerics",
        None,
        None,
    ]
    assert report["trials"][2]["extra_saved_bytes"] == 80
    assert torch.equal(x, torch.ones_like(x))


def test_fused_must_pass_compiled_interlayer_boundary(monkeypatch):
    policy = rtx.AutotunePolicy.preset("balanced", allow_residual_fusion=True)
    x = torch.ones(4, 16)

    class Graph:
        def replay(self):
            pass

    monkeypatch.setattr(block, "_capture", lambda *args: (Graph(), (x,), 0))
    monkeypatch.setattr(
        block,
        "compare",
        lambda *args, **kw: {
            "median_us": {"A": 100, "B": 90},
            "paired_speedup": 1.11,
            "block_speedups": [1.11] * 4,
        },
    )
    calls = []

    def stack(plan, *args):
        calls.append(plan.recipe)
        return (x * (1.04 if plan.recipe == "fused" else 1),)

    monkeypatch.setattr(block, "_stack_outputs", stack)

    def make(pair):
        return block._FFN("fused" if pair[1] else "recompute")

    best, _, records = block._search(make, (1, 3), x, (), {}, 2, 0, policy, 12)
    assert calls == ["recompute", "fused", "fused"]
    assert best == (0, 0) and records["trials"][0]["reject"] == "stack_numerics"
    calls.clear()
    best, _, _ = block._search(make, (1, 2), x, (), {}, 1, 0, policy, 12)
    assert best == (0, 1) and not calls
