import json
from pathlib import Path

import pytest

from benchmarks.cohort_evidence import exact_tail, holm, interaction_stats
from benchmarks.cohort_recheck import block_ratio, passes


def test_joint_gain_requires_two_orders_and_beating_all_controls():
    rows = [
        {"average": 1.017, "passes": [1.03, 1.004], "additive_ms": -1},
        {"average": 1.016, "passes": [1.015, 1.017], "additive_ms": -1},
        {"average": 0.99, "passes": [0.99, 0.99], "additive_ms": -1},
    ]
    stats = interaction_stats(rows)
    assert stats["negative"] == 3
    assert stats["mean_1p5"] == stats["negative_joint_gain"] == 2
    assert stats["both_1p5"] == stats["negative_both_1p5"] == 1
    assert not passes([1.1])
    assert not passes([1.1, float("nan")])


def test_block_ratio_uses_fastest_alternative_and_rejects_drift():
    ms = {"parent": 4, "a": 3, "b": 3, "pair": 2, "local": 1}
    plan = {"configs": ms, "ids": list(ms)[:-1]}
    block = {
        "records": [
            {
                "cid": k,
                "eligible": True,
                "outcome": {"status": "ok", "median_ms": ms[k]},
            }
            for k in [*ms, *reversed(ms)]
        ],
        "changes": {"pair": [1, 3]},
    }
    score = block_ratio(plan, block)
    assert score["parent"] == 2 and score["best"] == 0.5
    assert score["control"] == "local" and score["changes"] == 4
    row = block["records"][0]
    row["eligible"] = False
    assert block_ratio(plan, block) is None
    row["eligible"] = True
    for metadata in (
        {"screen_only": True},
        {"sampling": {"collection": {"stationary": False}}},
    ):
        row["outcome"]["metadata"] = metadata
        assert block_ratio(plan, block) is None
    block["records"].pop()
    with pytest.raises(ValueError, match="mirrored"):
        block_ratio(plan, block)


def test_exact_sign_screen_and_holm():
    assert exact_tail(9, 12) == 299 / 4096
    assert exact_tail(12, 12) == 1 / 4096
    assert holm({"a": 0.01, "b": 0.011, "absent": 1}) == {
        "a": 0.03,
        "b": 0.03,
        "absent": 1,
    }


def test_report_keeps_transfers_separate_and_missing_in_denominator():
    path = Path(__file__).resolve().parents[1] / "docs/interaction_six_hour.json"
    report = json.loads(path.read_text())
    assert sum(t["n"] for t in report["trials"]) == report["scope"]["trials"]
    native = {
        r["model"]: r
        for r in report["replays"]
        if r["device"] == r["screen_device"] and r["origin"] in ("contrast", "grouped")
    }
    nominated = {r["model"] for r in report["shortlist"]}
    assert nominated - set(native) == set(report["missing_native"])
    assert nominated == set(map(int, report["adjusted"]))
    assert report["adjusted"] == holm(
        {str(i): native.get(i, {}).get("p", 1) for i in nominated}
    )
    for r in report["replays"]:
        if r["valid"] < 12 or not r["complete"]:
            assert r["p"] == 1
        assert r["wins"] == sum(b["best"] >= 1.015 for b in r["blocks"])
        for b in r["blocks"]:
            winner = r["ids"][-1]
            assert (
                b["best"]
                == min(t for k, t in b["ms"].items() if k != winner) / b["ms"][winner]
            )


def test_shape_overlap_ignores_activation_saving():
    from benchmarks.cohort_evidence import mlp_shape

    base = {"m": 1024, "k": 512, "h": 2048, "o": 512}
    assert mlp_shape(base) == mlp_shape({**base, "backward_state": "mxfp8"})
    assert mlp_shape(base) != mlp_shape({**base, "m": 2048})
