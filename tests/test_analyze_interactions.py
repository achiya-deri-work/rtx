import json
from pathlib import Path

import pytest

from benchmarks.analyze_interactions import controlled, paired_finalists


def test_pair_must_beat_strongest_arm_each_pass():
    records = [
        {"arm": a, "eligible": True, "outcome": {"median_ms": v}}
        for a, v in zip(
            [0, 1, 2, 3, 3, 2, 1, 0], [10, 8, 9, 7, 8.1, 9, 8, 10], strict=True
        )
    ]
    p = {
        "parent_ms": 10,
        "a_ms": 8,
        "b_ms": 9,
        "joint_ms": 7.55,
        "interaction_ms": 0.55,
        "records": json.dumps(records),
    }
    row = controlled(p)
    assert row["average"] > 1.02
    assert min(row["passes"]) < 1
    records[0]["eligible"] = False
    p["records"] = json.dumps(records)
    with pytest.raises(ValueError, match="unstable"):
        controlled(p)


def test_finalist_comparison_requires_actual_parent():
    outcomes = {
        k: {"outcome": {"status": "ok", "median_ms": v}}
        for k, v in (("a", 4), ("b", 2))
    }
    c = {"confirmation": {"status": "complete", "rounds": [{"outcomes": outcomes}] * 2}}
    row = {"config_id": "b", "parent": "a", "confirmation": json.dumps(c)}
    assert paired_finalists(row) == [2, 2]
    assert not paired_finalists({**row, "parent": "missing"})
    c["confirmation"]["timing_unreliable"] = ["a"]
    assert not paired_finalists({**row, "confirmation": json.dumps(c)})


def test_interim_snapshot():
    data = json.loads(
        (
            Path(__file__).resolve().parents[1] / "docs/interaction_snapshot.json"
        ).read_text()
    )
    assert (
        sum(r["eligible"] for r in data["families"].values())
        == data["grouped"]["eligible"]
    )
    assert (
        sum(r["strong"] for r in data["selected_over_2pct"])
        == data["grouped"]["strong"]
    )
    assert data["controlled"]["mean_over_2pct"] == len(data["controlled"]["best"])
    assert all(min(r["passes"]) < 1.02 for r in data["controlled"]["best"])
    assert data["scope"]["fused"] == 0
    assert data["fused_components"]["models"] == 10
