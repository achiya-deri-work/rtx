"""Regression checks for confirmation budgets, cold lookup and selective tuning."""

import pytest

from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.orchestrator import _admission_stop, _confirmation_deadline
from rtx.autotune.routing import make_flat_effort_autotuner, make_routing_adapter
from rtx.autotune.store import InMemoryTuningStore
from rtx.autotune.transformer import _FFN, _selective_shortlists, tune_transformer_block
from tests.test_search_admission import trial


def test_mlp_switch_reserves_before_expensive_fourth_trial():
    # Recorded shared-MLP trace, warmed through a preceding control graph.
    rows = [
        trial(0.276, 3.027, 0.203),
        trial(0.104, 0.552, 0.198),
        trial(0.087, 1.537, 0.198),
    ]
    assert _admission_stop(rows, 6.2, 2, 0.005, 3, adaptive=False) is None
    assert (
        _admission_stop(rows, 6.2, 2, 0.005, 3, adaptive=False, mlp=True)
        == "predicted_confirmation_cost"
    )
    assert _admission_stop(rows, 12, 2, 0.005, 3, adaptive=False, mlp=True) is None
    assert (
        _admission_stop(rows[:1], 0.01, 2, 0.005, 3, adaptive=False, mlp=True) is None
    )


def test_paired_reserve_is_bounded_and_family_scoped():
    def deadline(elapsed, family="balanced_routing", eligible=2, progressive=True):
        return _confirmation_deadline(
            100,
            15,
            elapsed,
            3,
            family=family,
            eligible=eligible,
            progressive=progressive,
        )

    assert deadline(9) == 115
    assert deadline(14) == 117
    assert deadline(17) == 118
    assert deadline(30) == 118
    assert deadline(14, "mxfp8_recompute_mlp") == 117
    assert deadline(14, "other") == 115
    assert deadline(14, eligible=1) == 115
    assert deadline(14, progressive=False) == 115


def test_long_wide_routing_orders_forward_preserving_schedules_first():
    a = make_routing_adapter(30720, 60, 4, None, device={"multiprocessor_count": 170})
    t = make_flat_effort_autotuner(
        a, InMemoryTuningStore(), AutotunePolicy.preset("quick", finalist_rounds=2)
    )
    first = t.coverage_proposals[0]
    assert first.metadata["contrast"] == "preserve_forward_transport"
    c = first.config
    assert c.forward == a.initial_config.forward
    assert c.flat_row_backend == a.initial_config.flat_row_backend
    assert c.flat_column_shards_forward == a.initial_config.flat_column_shards_forward
    assert c.flat_column_shards_backward > 0 and c.qb_backend == "native_warp_wide"
    assert a.rejection(c) is None


def test_selective_keeps_first_measured_schedule_per_storage_option():
    groups = [_FFN("recompute"), _FFN("mxfp8"), _FFN("fused"), _FFN("mxfp8", warps=8)]
    assert _selective_shortlists([0, 1, 2], groups) == ([0], groups[:3])
    experts = [_FFN("experts", experts="winner"), _FFN("experts", experts="second")]
    assert _selective_shortlists([0, 1], experts) == ([0], experts[:1])
    with pytest.raises(ValueError, match="refinement"):
        tune_transformer_block(
            None,
            None,
            None,
            None,
            None,
            depth=1,
            tuning_policy=None,
            cu_seqlens=None,
            max_seqlen=1,
            refinement="typo",
        )


def test_plain_and_expert_objects_have_distinct_abis(monkeypatch, tmp_path):
    from cutlass import cute

    from rtx.kernels import _expert_cache as cache
    from tests.test_expert_executable_cache import Kernel

    monkeypatch.setenv("RTX_CUTE_OBJECT_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("RTX_EXPERT_CUTE_CACHE_DIR", raising=False)
    monkeypatch.setattr(cache, "_target", lambda: "gpu")
    monkeypatch.setattr(cache, "_stats", cache.Counter())
    monkeypatch.setattr(cute, "compile", lambda *args, **kwargs: Kernel())
    monkeypatch.setattr(cache, "_plain_load", lambda path: "plain")
    monkeypatch.setattr(cache, "_load", lambda path: "packed")
    for _ in range(2):
        assert isinstance(
            cache.compile_static(("variable",), options="O3", enabled=False), Kernel
        )
    assert not cache._stats
    for fn, abi in ((cache.compile_static, "plain"), (cache.compile_packed, "packed")):
        assert isinstance(fn(("contract",), options="O3"), Kernel)
        assert fn(("contract",), options="O3") == abi
        assert isinstance(fn(("contract",), options="O2"), Kernel)
    assert isinstance(
        cache.compile_static(("contract",), options="O3", capacity_default=True), Kernel
    )
    assert (
        cache.compile_static(("contract",), options="O3", capacity_default=True)
        == "packed"
    )


@pytest.mark.parametrize("count", [2, 4, 6, 7, 8])
def test_gemm_capacity_default_applied_only_on_reload(monkeypatch, count):
    from types import SimpleNamespace

    from cutlass import cute

    from rtx.kernels import _expert_cache as cache

    monkeypatch.setattr(
        cute.runtime,
        "load_module",
        lambda *_args, **_kwargs: SimpleNamespace(func=lambda *args: args),
    )
    args = tuple(range(count))
    assert cache._load("dummy")(*args) == (*args, None)
    assert cache._plain_load("dummy")(*args) == args


def test_fixed_route_metrics_report_small_absolute_norms():
    import torch

    from benchmarks.fixed_route_probe import metrics

    ref = [torch.ones(2), torch.ones(3), torch.tensor([0.005])]
    candidate = [*ref[:2], torch.tensor([0.006])]
    row = metrics(["output", "dx", "bias"], ref, candidate)
    assert row["worst"] == "bias"
    assert row["relative"][-1] == pytest.approx(0.2)
    assert row["norms"][-1] == pytest.approx([0.005, 0.006, 0.001])
    with pytest.raises(FloatingPointError):
        metrics(["bad"], ref[:1], [torch.full_like(ref[0], torch.nan)])


def test_followup_records():
    import gzip
    import json
    from pathlib import Path

    from benchmarks.model_autotune import summarize

    path = Path(__file__).resolve().parents[1] / "docs/tuning_followup.json.gz"
    data = json.loads(gzip.decompress(path.read_bytes()))
    for family in ("routes", "selection", "confirmation"):
        for record in data[family].values():
            if "paired" in record:
                p = record["paired"]
                assert p == summarize(p["groups"], p["gap"], p["repeats"])
                assert len(p["groups"]) == 4 and p["gap"] == 4
            if "checks" in record:
                assert record["qualified"] == all(
                    max(row["between"]) <= 0.01 for row in record["checks"]
                )
            if "errors" in record:
                assert len(record["errors"]) == 2
                assert max(map(max, record["errors"])) <= 0.01
    for label, changed in {
        "moe1b/fixed4": 107,
        "moe1b/fixed6": 12,
        "moe1b/fixed7": 0,
        "moe768/fixed4": 9,
        "moe768/fixed5": 0,
    }.items():
        record = data["routes"][label]
        rows = record["fixed_routes"]
        assert len(rows) == 6
        assert sum(r["changed"] for r in rows) == changed
        for row in rows:
            for key in ("ordinary", "fixed"):
                values = row[key]
                expected = [
                    delta / max(ref, 1e-10) for ref, _, delta in values["norms"]
                ]
                assert values["relative"] == pytest.approx(expected, rel=1e-5)
                assert len(expected) == len(record["tensors"])
    for case in ("dense512", "moe768"):
        assert data["selection"][case + "/compare"]["same_components"]
    for case in ("dense512", "moe512-skew"):
        phases = data["objects"][case]
        export = phases["export"]["objects"]
        reuse = phases["reuse"]["objects"]
        assert export["exports"] == export["builds"] > 0
        assert reuse.get("builds", 0) == 0
        assert reuse["hits"] == export["exports"] + export.get("hits", 0)
        for phase in ("control", "export", "reuse", "repeat"):
            run = phases[phase]
            assert run["winners"] == phases["control"]["winners"]
            assert sum(run["exclusive_ns"].values()) == run["prepare_ns"]
            assert len(run["checks"]) == 2
            for check in run["checks"]:
                assert max(check["max_relative_l2"], check["max_replay"]) <= 0.01


def test_saved_mlp_admits_fourth_probe_with_finalist_reserve():
    rows = [trial(0.616, 1.25, 0.2), trial(0.20, 2.9, 0.2), trial(0.249, 0.83, 0.2)]

    def stop(seconds, saved=True):
        return _admission_stop(
            rows, seconds, 2, 0.005, 3, adaptive=False, mlp=True, saved_mxfp8=saved
        )

    assert stop(6.2) is None
    assert stop(6.2, False) == stop(3) == "predicted_confirmation_cost"
    rows.append(trial(0.19, 0.6, 0.2))
    assert stop(6.2) == "predicted_confirmation_cost"


def test_selective_default_and_hard_route_guard():
    import inspect
    from types import SimpleNamespace

    import torch

    from rtx.autotune.transformer import _preserve_transport, _same_experts

    assert (
        inspect.signature(tune_transformer_block).parameters["refinement"].default
        == "selective"
    )

    def route(indices):
        return SimpleNamespace(
            expert_ids=torch.empty(3, 4), inverse=torch.tensor(indices)
        )

    base = route([[0, 5], [1, 9]])
    assert _same_experts(base, route([[6, 2], [10, 3]]))
    assert not _same_experts(base, route([[6, 10], [3, 2]]))
    a = make_routing_adapter(30720, 60, 4, None, device={"multiprocessor_count": 170})
    t = make_flat_effort_autotuner(
        a, InMemoryTuningStore(), AutotunePolicy.preset("quick", finalist_rounds=2)
    )
    c = t.coverage_proposals[0].config
    assert _preserve_transport(a.initial_config, c) == c


def test_route_check_success_cache_only(tmp_path):
    from rtx.autotune.transformer import MXFP8Problem, _cached_route_check
    from rtx.autotune.winners import RuntimeWinnerKey

    key = RuntimeWinnerKey(
        "transformer_route_check",
        MXFP8Problem(128, 128, 128),
        "hot",
        "fake",
        1,
        variant="v1",
    )
    candidate = object()

    def check(fn, mode="reuse"):
        policy = AutotunePolicy.preset("quick", cache_behavior=mode)
        return _cached_route_check(key, tmp_path, policy, candidate, fn)

    assert check(lambda: None) is None
    assert not (tmp_path / key.relative_path).exists()
    assert check(lambda: candidate) is candidate
    assert check(lambda: pytest.fail("repeated qualification")) is candidate
    assert check(lambda: None, "refine") is None
    assert check(lambda: None) is None


def test_route_qualification_rejects_second_batch_gradient(monkeypatch):
    import torch

    from rtx.autotune import transformer

    monkeypatch.setattr(transformer, "_compiled", lambda plan, *_: plan)

    def baseline(x):
        return x

    def candidate(x):
        return x + 0.02 * (x.detach() - 1) * (x - x.detach())

    def qualify(second):
        return transformer._qualify_route(
            baseline,
            candidate,
            (),
            {},
            (torch.ones(2), torch.full((2,), second)),
            lambda: torch.ones(2),
        )

    assert qualify(1.0) is candidate
    assert qualify(2.0) is baseline


def test_selective_qualification_measurements():
    import gzip
    import json
    from pathlib import Path

    from benchmarks.model_autotune import summarize

    path = Path(__file__).resolve().parents[1] / "docs/block_qualification.json.gz"
    data = json.loads(gzip.decompress(path.read_bytes()))
    models = data["models"]
    assert set(models) == {"dense512", "dense1024", "moe512", "moe768", "moe1b"}
    for row in models.values():
        run = row["reload"]
        assert run["env"] == row["cold"]["env"]
        assert run["qualified"] and run["refinement"] == "selective"
        for check in run["checks"]:
            assert len(check["between"]) == len(run["tensors"])
            assert max(check["between"]) <= 0.01
        timing = run["paired"]
        replay = summarize(timing["groups"], timing["gap"], timing["repeats"])
        assert replay["speedup"] == pytest.approx(timing["speedup"])
    guarded = models["moe1b"]["reload"]
    assert guarded["routing_guard"] == "preserved"
    assert len(guarded["fixed_routes"]) == len(guarded["checks"]) == 6
    assert all(r["changed"] == 0 for r in guarded["fixed_routes"])
    assert data["qualification"][0]["config"]["qualified"]
    assert data["full_vs_selective"]["same_components"]
    cache = data["objects"]
    assert (
        cache["export"]["objects"]["exports"] == cache["reuse"]["objects"]["hits"] == 62
    )
    assert cache["reuse"]["build_count"] == 0
    for phase in cache.values():
        assert phase["winners"] == cache["control"]["winners"]
        assert max(c["max_relative_l2"] for c in phase["checks"]) <= 0.01
