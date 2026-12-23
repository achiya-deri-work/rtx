"""Replay the measured block comparisons without CUDA."""

import gzip
import json
from pathlib import Path

from benchmarks.model_autotune import MODELS, summarize


def test_block_profile():
    archive = Path(__file__).resolve().parents[1] / "docs/block_startup_profile.json.gz"
    results = json.loads(gzip.decompress(archive.read_bytes()))
    for name in MODELS:
        model = results["models"][name]
        cold = model["cold"]
        reload = model["reload"]
        assert [s["name"] for s in reload["stages"]] == ["_shortlists"]
        assert all(
            cold[k] == reload[k] for k in ("env", "recipe", "attention", "extra_bytes")
        )
        for run in (cold, reload):
            assert 0 < run["seconds"] < run["ready_s"]
            assert all(end >= start for _, start, end in run["intervals"])
        for run in (reload, model.get("route"), model.get("diagnostic")):
            if run is None:
                continue
            paired = run["paired"]
            assert paired["gap"] == 4 and len(paired["groups"]) == 4
            assert paired == summarize(
                paired["groups"], paired["gap"], paired["repeats"]
            )
            assert len(run["checks"]) == 2
            for check in run["checks"]:
                assert max(check["tuned"]) <= 0.01
                assert max(check.get("off", check.get("challenger"))) <= 0.01
            assert run.get("qualified", True) == (
                max(max(c["between"]) for c in run["checks"]) <= 0.01
            )

    for pair in results["ordinary"].values():
        for phase in ("cold", "reload"):
            trace = pair[phase]
            assert sum(trace["exclusive_ns"].values()) == trace["prepare_ns"]
            assert sum(not b["hit"] for b in trace["builds"]) == trace["build_count"]


def test_block_reprofile():
    archive = Path(__file__).resolve().parents[1] / "docs/block_reprofile.json.gz"
    results = json.loads(gzip.decompress(archive.read_bytes()))
    assert set(results["models"]) == set(MODELS)
    sources = set()
    for name, model in results["models"].items():
        cold, warm = model["cold"], model["reload"]
        assert cold["model"] == warm["model"] == name
        assert all(
            cold[k] == warm[k]
            for k in ("env", "attention", "recipe", "extra_bytes", "refinement")
        )
        sources.add(cold["env"]["source"])
        assert cold["refinement"] == "full"
        assert not any(
            k in warm
            for k in ("preserve_forward", "original_attention", "router_trial")
        )
        assert [stage["name"] for stage in warm["stages"]] == ["_shortlists"]
        assert len(warm["checks"]) == 2
        for check in warm["checks"]:
            assert len(check["between"]) == len(warm["tensors"])
            assert max(*check["off"], *check["tuned"]) <= 0.01
        assert warm["qualified"] == all(
            max(check["between"]) <= 0.01 for check in warm["checks"]
        )
        p = warm["paired"]
        assert [group["order"] for group in p["groups"]] == [
            "ABBABAAB",
            "BAABABBA",
            "BAABABBA",
            "ABBABAAB",
        ]
        assert p["gap"] == 4
        assert p == summarize(p["groups"], p["gap"], p["repeats"])
        for run in (cold, warm):
            assert 0 < run["seconds"] < run["ready_s"]
            assert run["intervals"]
        assert model["winners"] and model["sessions"]
    assert len(sources) == 1
    swap = results["dense_swap"]
    current, previous = swap["configs"]
    assert current["id"] != previous["id"]
    assert current["config"] in [
        w["config"] for w in results["models"]["dense512"]["winners"].values()
    ]
    pair = swap["paired"]
    assert pair == summarize(pair["groups"], pair["gap"], pair["repeats"])
    assert len(swap["checks"]) == 2
    for check in swap["checks"]:
        assert max(check["between"]) <= 0.01
        assert max(map(max, check["replay"])) <= 0.01
    phases = results["factories"]
    assert phases["reuse"]["winners"] == phases["repeat"]["winners"]
    assert phases["reuse"]["objects"]["hits"] > 0
    assert not phases["reuse"]["objects"].get("builds")
    for trace in phases.values():
        assert sum(trace["exclusive_ns"].values()) == trace["prepare_ns"]
        assert len(trace["cute_requests"]) == trace["calls"]["cute_compile"]
        assert all(req["inclusive_ns"] > 0 for req in trace["cute_requests"])
        assert (
            max(max(c["max_relative_l2"], c["max_replay"]) for c in trace["checks"])
            <= 0.01
        )
