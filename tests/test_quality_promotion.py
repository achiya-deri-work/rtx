"""Adversarial checks on full-FFN promotion evidence."""

import json
import math

import pytest

from benchmarks.acquisition_cohort import architecture, fold, geometries
from benchmarks.quality_deployment import BATCHES, read_runs
from benchmarks.quality_promotion import ARMS, panel
from benchmarks.quality_release import checks, timing
from benchmarks.quality_replay import block_order
from benchmarks.quality_train import shape
from benchmarks.search_learning import MLP


def test_panel_disjoint_balanced_and_reproducible():
    first = panel([], [])
    assert first == panel([], [])
    assert len({architecture(c["spec"]) for c in first}) == len(first) == 12
    forbidden = [c["spec"] for c in first]
    geometry = {shape(f, w) for s in forbidden for f, w in geometries(s).items()}
    other = panel(forbidden, [])
    for case in other:
        s = case["spec"]
        assert s["heads"] in (4, 8, 12, 16, 24, 32)
        assert s["heads"] % s["kv"] == 0 and fold(s) == "test"
        assert all(shape(f, w) not in geometry for f, w in geometries(s).items())
    for board in (0, 1):
        shard = [c for c in first if c["board"] == board]
        assert len(shard) == 6
        assert sum(bool(c["spec"]["experts"]) for c in shard) == 3
        assert sum(c["order"][0] == "quality" for c in shard) == 3


def test_read_runs_fails_closed_on_missing_winner_and_environment(tmp_path):
    case = {"index": 0, "spec": {"experts": 0}}
    for arm in ARMS:
        d = tmp_path / f"0-{arm}"
        d.mkdir()
        obj = {
            "case": case,
            "env": {},
            "arm": arm,
            "errors": [],
            "searches": [{"family": MLP}],
            "winners": [{"family": MLP, "config_id": "abc", "fallback": False}],
        }
        (d / "result.json").write_text(json.dumps(obj))
    assert set(read_runs(tmp_path, case, {})) == set(ARMS)
    with pytest.raises(ValueError, match="changed"):
        read_runs(tmp_path, case, {"board_hash": "other"})
    obj["winners"][0]["fallback"] = True
    (d / "result.json").write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="missing"):
        read_runs(tmp_path, case, {})


def samples():
    result = []
    for i in range(4):
        order = block_order(ARMS, i)
        t = {"current": 1.10, "quality": 1.04, "deep": 1}
        result.append({"order": order, "ms": [t[a] * (1 + i / 10) for a in order]})
    return result


def test_replay_uses_paired_ratios_and_flags_missed_deep_schedule():
    rows = samples()
    result = timing(rows)
    assert result["speedup"] == pytest.approx(1.10 / 1.04)
    assert result["regret"]["quality"] == pytest.approx(4)
    assert result["consistent_misses"] == ["deep"]
    assert result["decision"] == "win"
    rows[1]["ms"] = [2 if a == "quality" else 1 for a in rows[1]["order"]]
    assert timing(rows)["decision"] == "inconclusive"
    rows[1]["ms"][1] = math.nan
    with pytest.raises(ValueError, match="timing"):
        timing(rows)
    rows[1]["order"] = []
    with pytest.raises(ValueError, match="order"):
        timing(rows)
    with pytest.raises(ValueError, match="incomplete"):
        timing(rows[:3])


def test_numerics_require_every_tensor_and_every_batch():
    batches = [
        {"quality": {"relative_l2": [0.0, 0.0, 0.005], "changed_tokens": 0}}
        for _ in range(BATCHES)
    ]
    batches[1]["quality"]["recapture_l2"] = [0.0, 0.0, 0.0]
    data = {
        "batches": batches,
        "tensors": ["out", "dx", "dw"],
        "case": {"spec": {"experts": 32}},
    }
    assert checks(data, "quality")["valid"]
    batches[-1]["quality"]["changed_tokens"] = 1
    assert not checks(data, "quality")["valid"]
    batches[-1]["quality"]["changed_tokens"] = 0
    batches[1]["quality"]["recapture_l2"][2] = 0.011
    assert not checks(data, "quality")["valid"]
    batches[1]["quality"]["recapture_l2"] = []
    with pytest.raises(ValueError, match="missing"):
        checks(data, "quality")


def test_published_results_recompute_from_raw_blocks_and_frozen_prior(tmp_path):
    from pathlib import Path

    from benchmarks.quality_release import aggregate, restore_panel, transport_audit
    from benchmarks.quality_report import unpack

    repo = Path(__file__).resolve().parents[1]
    raw = repo / "docs/autotuning_promotion.json"
    root = tmp_path / "frozen"
    unpack(root, repo / "autotune_priors/quality_opening_v1.json.gz")
    restore_panel(root, raw)
    with pytest.raises(FileExistsError):
        restore_panel(root, raw)
    data = json.loads(raw.read_text())
    rows = data["rows"]
    assert len(rows) == 12
    assert len({r["env"]["board_hash"] for r in rows}) == 2
    seen = {
        shape(f, w)
        for c in json.loads((root / "plan.json").read_text())["models"]
        for f, w in geometries(c["spec"]).items()
    }
    seen.update(
        shape(r["family"], w)
        for r in json.loads((root / "rules.json").read_text())
        for w in r["positive"]
    )
    bank = json.loads((root / "quality_model.json").read_text())["donors"]
    seen.update(shape(f, x["w"]) for f, entries in bank.items() for x in entries)
    for row in rows:
        assert fold(row["case"]["spec"]) == "test"
        for f, w in geometries(row["case"]["spec"]).items():
            assert shape(f, w) not in seen
            seen.add(shape(f, w))
        assert row["gap"] == 4 and row["repeats"] > 0
        for arm in ARMS:
            assert checks(row, arm) == row["checks"][arm]
            cold = row["cold"][arm]
            assert row["arms"][arm]["resolved"] == {
                k: w["id"] for k, w in cold["winners"].items()
            }
            for w in cold["winners"].values():
                assert 0 < w["eligible"] <= w["trials"] <= (32 if arm == "deep" else 16)
                assert sum(w["status"].values()) == w["trials"]
        metrics = timing(row["blocks"])
        if "transport" in row:
            diag = row["transport"]
            assert diag["audit"] == transport_audit(diag)
            assert diag["env"] == row["env"] and diag["case"] == row["case"]
            configs = diag["configs"]
            assert configs["experts_only"] == configs["current"]
            forward = {"forward", "flat_row_backend", "flat_column_shards_forward"}
            assert configs["preserve"] == {
                **configs["quality"],
                **{k: configs["current"][k] for k in forward},
            }
        ratios = metrics["ratios"]
        assert row["spread_flag"] == (max(ratios) / min(ratios) > 1.02)
        if row["spread_flag"]:
            repeat = row["repeat"]
            assert repeat["env"] == row["env"] and repeat["case"] == row["case"]
            for arm in ARMS:
                assert repeat["arms"][arm]["resolved"] == row["arms"][arm]["resolved"]
                assert checks(repeat, arm) == repeat["checks"][arm]
            assert timing(repeat["blocks"])["ratios"] == repeat["stats"]["ratios"]
        if row["arms"]["current"]["resolved"] == row["arms"]["quality"]["resolved"]:
            metrics["decision"] = "identical"
        assert metrics == {k: row["stats"][k] for k in metrics}
    assert aggregate(rows) == data["all"]
    assert aggregate([r for r in rows if r["case"]["spec"]["experts"]]) == data["moe"]
    assert (
        aggregate([r for r in rows if not r["case"]["spec"]["experts"]])
        == data["dense"]
    )
