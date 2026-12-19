"""Keep the training review reproducible without running timings in CI."""
import gzip
import json
from pathlib import Path
from statistics import median

import pytest

from benchmarks.review_training_paths import attention_case, summarize


@pytest.fixture(scope="module")
def report():
    path = Path(__file__).resolve().parents[1] / "docs/transformer_stack/training_review.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope="module")
def defaults():
    path = Path(__file__).resolve().parents[1] / "docs/transformer_stack/mlp_defaults.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope="module")
def panels():
    path = Path(__file__).resolve().parents[1] / "docs/transformer_stack/mxfp8_flash_attention.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope="module")
def projected_plans():
    path = Path(__file__).resolve().parents[1] / "docs/transformer_stack/projected_plans.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope="module")
def state_tuning():
    path = Path(__file__).resolve().parents[1] / "docs/transformer_stack/state_tuning.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.mark.parametrize("study", ["report", "defaults", "panels", "projected_plans", "state_tuning"])
def test_paired_training_records(study, request):
    report = request.getfixturevalue(study)
    for key, row in report["records"].items():
        m = row["metadata"]
        assert m["before"]["device"] == m["after"]["device"], key
        assert row["latency_ms"] == summarize(row), key
        assert [g["order"] for g in row["groups"]] == [
            "ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"
        ]
        assert row["gap_s"] == 4 and row["latency_ms"]["A"]["n"] == row["latency_ms"]["B"]["n"] == 16
        ratios = [median(group["B"]) / median(group["A"]) for group in row["groups"]]
        assert row["summary"]["speedup_a_over_b"] == pytest.approx(1 / median(ratios)), key
        if "workload" in m:
            case = attention_case(m["case"])
            assert case.q_lengths == tuple(m["workload"]["q_lengths"])
            assert case.k_lengths == tuple(m["workload"]["k_lengths"])
            assert (case.hq, case.hkv, case.d, case.causal) == tuple(
                m["workload"][k] for k in ("hq", "hkv", "d", "causal")
            )


def test_projection_free_comparisons(panels):
    records = panels["records"]
    for case in ("images", "images128", "text64", "text", "cross"):
        raw = records[f"unprojected-{case}"]["metadata"]
        composed = records[f"panels-{case}"]["metadata"]
        assert raw["workload"] == composed["workload"]
        assert (raw["A"], raw["B"]) == ("rtx_bf16_tuned", "mxfp8_flash_attention")
        assert (composed["A"], composed["B"]) == ("bf16", "panels")
        assert len(raw["relative_l2"]) == 4
        assert len(composed["relative_l2"]) == (9 if case == "cross" else 8)
        for m in (raw, composed):
            assert m["relative_l2"][0] < .08 and max(m["relative_l2"][1:]) < .12
            calls = {k: n for k, n, _ in m["arms"][1]["kernels_us"]}
            assert calls["pack_square_pv_value"] == 3
            assert calls["packed_forward"] == calls["_pack_dout"] == calls["packed_backward"] == 1


def test_shared_expert_control_matches_qualification(report):
    q = report["qualification"]["deployment_qualification"]
    a, b = report["records"]["challenger-images"]["metadata"]["plans"]
    assert a["router"] == b["router"]
    assert a["routed"] == b["routed"]
    assert a["shared"] == q["incumbent"]
    assert b["shared"] == q["challenger"]
    assert len(q["samples_ms"]["challenger"]) + len(q["failures"]) == q["rounds"]


def test_requalify_archived_mlp_pair(report, defaults):
    from rtx.autotune.deployment_qualification import qualify_pair
    from rtx.autotune.outcomes import TrialOutcome

    old = report["qualification"]["deployment_qualification"]
    new = defaults["injected_round_zero"]
    before = report["records"]["moe-images"]["metadata"]["plans"][1]
    after = defaults["records"]["moe-recovery"]["metadata"]["plans"][1]
    assert before["router"] == after["router"] and before["routed"] == after["routed"]
    assert before["shared"] == old["incumbent"] and after["shared"] == old["challenger"]
    assert new["exact"] and [c["calls"] for c in new["calls"][:4]] == [24,24,48,48]
    assert old["failures"][0]["round"] == 0 and old["failures"][0]["candidate"] == "challenger"
    calls = iter(new["calls"])
    def run(name, retry=False):
        call = next(calls)
        assert call["retry"] == retry
        unstable = name == "new" and call is new["calls"][1]
        return TrialOutcome("ok", call["median_ms"],
                            metadata={"sampling":{"collection":{"stationary":not unstable}}})
    winner, decision = qualify_pair("old", "new", run, remeasure=lambda name: run(name, True))
    assert winner == "new" and next(calls, None) is None
    assert decision["samples_ms"] == new["decision"]["samples_ms"]
    assert len(decision["paired_speedups"]) == 6 and len(decision["retries"]) == 1
    assert defaults["mlp_cache_probe"]["runtime"] == defaults["mlp_cache_probe"]["policy_for"]


def test_replay_projected_plan_selection(projected_plans):
    from rtx.autotune.attention_plans import _score
    from rtx._qk_mxfp8_schedule import PLANS

    records = projected_plans["records"]
    assert len(records) == 8
    for row in records.values():
        m = row["metadata"]
        assert len(row["trials"]) == 7 and len(m["workload_samples"]) == 2
        work = m["workload"]
        holdout = [work["q_lengths"], work["k_lengths"]] if m["case"] == "cross" else work["q_lengths"]
        assert holdout not in m["workload_samples"]
        eligible = []
        for index, trials in row["trials"].items():
            assert len(trials) == 2
            assert row["schedules"][index] == PLANS[int(index)].name
            assert all(max(t["errors"]) <= .005 for t in trials)
            score = _score(trials, .005)
            if score is not None:
                eligible.append((score, int(index)))
        assert m["plan"] == max(eligible, default=(1., 0))[1]
        assert m["B"] == PLANS[m["plan"]].name
        assert max(m["relative_l2"]) < .005


def test_saved_and_ragged_tuning(state_tuning):
    records = state_tuning["records"]
    assert len(records) == 6
    attention = records["ragged-text"]
    assert attention["metadata"]["plans"] == [[0, 0], [0, 3]]
    assert "8" in attention["trials"]
    assert max(attention["metadata"]["relative_l2"]) == 0
    profile = state_tuning["profile"]
    assert profile["lengths"] == attention["metadata"]["workload"]["q_lengths"]
    for tile in ("0", "3"):
        run = profile["timings"][tile]
        assert len(run["kernels_us"]) == 2 and len(run["samples_us"]) == 12
        assert max(run["relative_l2"]) == 0
        assert len(run["nsight_compute"]["launch__registers_per_thread"]) == 2
    assert records["op-linear_4096_512_512"]["metadata"]["A"] == "bf16"
    first = state_tuning["initial_fixed_repeats"]
    assert len(first) == 4
    for name in first:
        gate = name.startswith("op-gate")
        for study in (first, records):
            row = study[name]
            m = row["metadata"]
            assert m["A"] == ("forward_tuned" if gate else "recompute_tuned")
            assert m["B"] == "state_tuned"
            assert m["plan"]["state"] == ("bf16" if "bf16" in name else "mxfp8")
            assert len(m["relative_l2"]) == (3 if gate else 4)
            assert max(m["relative_l2"]) < .025
            assert len(row["trials"]) == 12
            assert any(t["status"] == "ok" and t["stationary"] and
                       len(t["numerics"]) == len(m["relative_l2"]) for t in row["trials"])
