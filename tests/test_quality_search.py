"""Quality ranking, coverage, calibration and paired measurement contracts."""

import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.quality_panel import BOARDS, family
from benchmarks.quality_regret import prefix, report, summary
from benchmarks.quality_replay import block_order, result, shortlist
from benchmarks.quality_report import unpack
from benchmarks.quality_search import coupled, distance, install
from benchmarks.quality_train import check_split, example
from benchmarks.search_learning import MLP, ROUTE
from rtx.autotune.core import Proposal
from rtx.autotune.routing import make_routing_adapter


def trial(cid, ms, **kwargs):
    return dict(
        config_id=cid,
        cid=cid,
        median_ms=ms,
        ms=ms,
        strategy="arm",
        **dict({"status": "ok", "eligible": True, "at": 1.0}, **kwargs),
    )


def test_regret_excludes_failed_and_screen_only_trials_and_duplicate_efforts():
    rows = [
        trial("x", 0.1, status="compile_error"),
        trial("y", 0.2, screen_only=True),
        trial("z", 0.3, eligible=False),
        trial("a", 1.5),
    ] * 4 + [trial("b", 1.0)]
    assert prefix(rows, 3) is None
    assert prefix(rows, 8)["regret"] == 50.0
    s = {
        "model": 3,
        "device": "board",
        "family": ROUTE,
        "context": {"workload": {}},
        "rows": rows,
    }
    r = report([dict(s, rows=rows[:16]), s])
    assert r["8"]["pooled"] == {
        "n": 1,
        "p50": 50.0,
        "p90": 50.0,
        "p99": 50.0,
        "worst": 50.0,
    }
    assert r["16"]["pooled"] == {"n": 0}
    assert summary(range(100))["p99"] == 98


def adapter():
    return make_routing_adapter(
        16384,
        16,
        4,
        None,
        device={
            "multiprocessor_count": 170,
            "capability": [12, 0],
            "total_memory": 32 << 30,
        },
    )


def test_composition_requires_disjoint_exact_transitions():
    a = adapter()
    c = replace(a.initial_config, qb_backend="native_warp", metadata_backend="cute")

    def rule(name, fields):
        return ((), {"id": name, "family": ROUTE, "changes": fields})

    one = rule("a", {"qb_threads": [128, 256], "quota_early_exit": [False, True]})
    two = rule("b", {"metadata_threads": [128, 256], "quota_threads": [128, 256]})
    matches = list(coupled(a, [c], [one, two]))
    assert {x[2] for x in matches} == {("a",), ("b",), ("a", "b")}
    both = matches[-1][1]
    assert both.qb_threads == both.metadata_threads == both.quota_threads == 256
    assert both.quota_early_exit
    assert not list(coupled(a, [both], [one, two]))
    assert not any(len(x[2]) > 1 for x in coupled(a, [c], [one, one]))


def test_plan_is_legal_unique_and_protects_controls(tmp_path):
    a = adapter()
    dummy = {"trees": [], "bias": 0.5, "probability": False}
    model = {"rank": {ROUTE: dummy}, "mutation": dummy, "donors": {ROUTE: []}}
    (tmp_path / "quality_model.json").write_text(json.dumps(model))
    (tmp_path / "rules.json").write_text("[]")
    controls = [
        Proposal(replace(a.initial_config, flat_column_shards_forward=i), "control")
        for i in (4, 8, 16)
    ]
    tuner = SimpleNamespace(adapter=a, coverage_proposals=controls * 2)
    audit = install(tuner, tmp_path)
    assert audit["counts"]["duplicate"] >= 3
    assert tuner.coverage_proposals[:3] == controls
    ids = [a.config_id(p.config) for p in tuner.coverage_proposals]
    assert len(ids) == len(set(ids)) and a.config_id(a.initial_config) not in ids
    assert all(a.rejection(p.config) is None for p in tuner.coverage_proposals)
    raw = a.serialize(a.initial_config)
    assert "backward.waves" in example(a.context.as_dict(), raw)
    assert distance(a.context, {"w": a.context.workload, "sm": 170}) == 0


def test_unseen_requires_disjoint_workloads_even_for_different_architectures():
    spec = {
        "width": 512,
        "hidden": 2048,
        "heads": 8,
        "kv": 8,
        "experts": 0,
        "top_k": 0,
        "shared": 0,
        "lengths": [512] * 4,
        "recipe": "ordinary",
    }
    plan = {"models": [{"split": "test", "spec": spec}]}
    session = {
        "spec": dict(spec, heads=4),
        "family": MLP,
        "context": {"workload": {"m": 2048, "k": 512, "h": 2048, "o": 512}},
    }
    with pytest.raises(ValueError, match="reserved"):
        check_split([session], plan)
    with pytest.raises(ValueError, match="mutation evidence"):
        check_split(
            [], plan, [{"family": MLP, "positive": [session["context"]["workload"]]}]
        )
    session["context"]["workload"]["m"] = 4096
    check_split([session], plan)
    assert sorted(sum(BOARDS, ())) == list(range(48, 60))
    assert sum(family(i) == MLP for i in sum(BOARDS, ())) == 6


def test_frozen_artifact_is_disjoint_and_cannot_overwrite_a_study(tmp_path):
    archive = (
        Path(__file__).resolve().parents[1]
        / "autotune_priors/quality_opening_v1.json.gz"
    )
    root = tmp_path / "frozen"
    unpack(root, archive)
    with pytest.raises(FileExistsError):
        unpack(root, archive)
    plan = json.loads((root / "plan.json").read_text())
    rules = json.loads((root / "rules.json").read_text())
    model = json.loads((root / "quality_model.json").read_text())
    assert (
        set(model["rank"])
        == set(model["donors"])
        == {family(i) for i in sum(BOARDS, ())}
    )
    check_split([], plan, rules)
    donors = [
        {"family": f, "positive": [entry["w"] for entry in entries]}
        for f, entries in model["donors"].items()
    ]
    check_split([], plan, donors)


def test_cutoff_is_strict_and_declines_unmatched_runs():
    def run(arm):
        return {
            "arm": arm,
            "seed": 2,
            "model": 50,
            "env": {},
            "workers": 6,
            "depth": 5,
            "auto_workers": False,
            "preview": "basic",
            "family": MLP,
            "context": {"workload": {}},
            "strategy_errors": [],
            "errors": [],
            "fixed_trials": 3,
            "seconds": 90,
            "records": [
                trial("on", 2.0, at=16.0),
                trial("late", 1.0, at=16.001),
                trial("noise", 0.1, at=5.0, eligible=False),
            ],
        }

    a, b = run("current"), run("quality")
    picks = shortlist([a, b], 16)
    assert picks["quality_budget"]["cid"] == "on"
    assert picks["quality_deep"]["cid"] == "late"
    b["records"][0]["screen_only"] = True
    with pytest.raises(ValueError, match="invalid eligible"):
        shortlist([a, b], 16)
    b["records"][0]["screen_only"] = False
    b["env"] = {"gpu": "different"}
    with pytest.raises(ValueError, match="env"):
        shortlist([a, b], 16)


def test_balanced_subsequences_and_unstable_replay():
    ids = "ABCD"
    picks = {
        "current_budget": "A",
        "current_deep": "B",
        "quality_budget": "C",
        "quality_deep": "D",
    }
    blocks = []
    for i in range(4):
        order = block_order(ids, i)
        for x, y in combinations(ids, 2):
            sub = "".join("A" if c == x else "B" for c in order if c in (x, y))
            assert sub == ("ABBABAAB" if i in (0, 3) else "BAABABBA")
        blocks.append(
            [
                {
                    "cid": c,
                    "eligible": True,
                    "ms": {"A": 1.1, "B": 1.05, "C": 1.0, "D": 1.2}[c],
                }
                for c in order
            ]
        )
    answer = result(picks, blocks)
    assert answer["decision"] == "quality"
    assert answer["regret"]["current_budget"] == pytest.approx(10.0)
    blocks[2][1]["eligible"] = False
    assert result(picks, blocks) == {"decision": "unstable"}


def test_recorded_comparison_matches_frozen_assets_and_deadlines(tmp_path):
    import hashlib

    repo = Path(__file__).resolve().parents[1]
    report = json.loads((repo / "docs/autotuning_quality.json").read_text())
    frozen = tmp_path / "frozen"
    unpack(frozen, repo / "autotune_priors/quality_opening_v1.json.gz")
    assert report["hashes"] == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.iterdir()
    }
    assert sorted(r["model"] for r in report["rows"]) == sorted(sum(BOARDS, ()))
    for row in report["rows"]:
        picks = {}
        for arm in ("current", "quality"):
            m = row["metrics"][arm]
            assert len(m["observations"]) == row["settings"]["fixed_trials"]
            eligible = [x for x in m["observations"] if x["eligible"]]
            assert all(not x["screen_only"] for x in eligible)
            by_cutoff = [x for x in eligible if x["at"] <= row["seconds"]]
            assert m["picked"] == min(by_cutoff, key=lambda x: x["ms"])["cid"]
            assert m["deep"] == min(eligible, key=lambda x: x["ms"])["cid"]
            picks[arm + "_budget"] = m["picked"]
            picks[arm + "_deep"] = m["deep"]
        assert set(row["configs"]) == set(picks.values())
        assert row["replay"] == result(picks, row["blocks"])
