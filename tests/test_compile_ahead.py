"""Compile concurrency must never add, drop or reorder a measured candidate."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from threading import Event

import pytest

from rtx.autotune._compile_jobs import Job, routing
from rtx.autotune.compile_ahead import _active, _inherit, _Pool, compile_ahead
from rtx.autotune.core import (
    DiscreteKernelAdapter,
    KernelContext,
    Proposal,
    TuningBudget,
)
from rtx.autotune.orchestrator import AutotuneOrchestrator, SequentialScheduler
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.store import InMemoryTuningStore
from rtx.autotune.strategies import RandomSearch
from rtx.routing import RoutingKernelConfig


def test_launch_plan_excludes_replaced_stages():
    w = {"m": 4096, "n": 32, "k": 4, "phase": "train", "sinkhorn_iterations": 4}
    tags = {"workload": {"real_tokens": 4095}}
    config = RoutingKernelConfig(
        flat_row_backend="warp", flat_column_shards_forward=4, metadata_backend="cute"
    )
    tasks = list(routing(w, tags, config))
    assert [j.symbol for j in tasks] == [
        "compile_sinkhorn_stage",
        "compile_flat_rows",
        "compile_flat_shards",
        "compile_sinkhorn_stage",
        "compile_metadata_forward",
        "compile_sinkhorn_stage",
        "compile_flat_rows",
        "compile_metadata_backward",
    ]
    assert tasks[4].args[3] == 4095
    assert tasks[5].args[-1] == "backward"


def test_bounded_compilation_and_first_hit_propagation(monkeypatch):
    mod = import_module("rtx.autotune.compile_ahead")
    started = Event()
    release = Event()

    def export(self, job):
        if job.symbol == "later":
            started.set()
            assert release.wait(timeout=5)
        return {}, "bad export" if job.symbol == "failed" else None

    class Worker:
        channel = None

        def __init__(self, target):
            self.channel = self

        def close(self):
            pass

        def join(self):
            pass

        run = export

    monkeypatch.setattr(mod, "_Worker", Worker)
    monkeypatch.setattr(mod, "jobs", lambda ctx, c: [Job("test", c, ())])
    p = _Pool(2, 2, None)
    token = _active.set(p)
    try:
        with ThreadPoolExecutor(1) as thread:
            assert thread.submit(_inherit(_active.get)).result() is p
            assert thread.submit(_active.get).result() is None
        p.prepare(None, "now", ["later"])
        assert started.wait(timeout=5)
        release.set()
        p.prepare(None, "later", ["failed"])
        p.prepare(None, "failed")
    finally:
        release.set()
        _active.reset(token)
        p.close()
    assert p.stats["submitted"] == 3
    assert p.stats["reused"] == 2
    assert p.stats["errors"] == 1
    assert p.stats["unused"] == 0


def test_lookahead_respects_budget_history_and_legality():
    measured = []
    prepared = []

    class Compiler:
        depth = 4

        def prepare(self, ctx, c, upcoming):
            prepared.append((c, list(upcoming)))

    def evaluate(c):
        measured.append(c)
        return TrialOutcome("ok", median_ms=1 / (c + 1))

    adapter = DiscreteKernelAdapter(
        context=KernelContext("balanced_routing", 1, {}),
        initial_config=0,
        axes={"c": range(6)},
        config_id_fn=str,
        serialize_fn=lambda c: {"c": c},
        deserialize_fn=lambda d: d["c"],
        update_fn=lambda _c, _k, v: v,
        evaluator=evaluate,
        rejection_fn=lambda c: ("illegal", "example") if c == 2 else None,
    )
    store = InMemoryTuningStore()
    token = _active.set(Compiler())
    try:
        for budget in (3, 4):
            AutotuneOrchestrator(
                adapter,
                store,
                [RandomSearch()],
                SequentialScheduler((("random", None),)),
                TuningBudget(budget, 30),
                max_trials_includes_resumed=True,
                coverage_proposals=[
                    Proposal(c, "coverage") for c in (0, 1, 2, 1, 3, 4, 5)
                ],
            ).tune()
    finally:
        _active.reset(token)
    assert measured == [0, 1, 3, 4]
    assert prepared == [(0, [1, 3]), (1, [3]), (3, []), (4, [])]
    assert all(
        "compile_ahead_wait_s" in row["metadata"]
        for row in store.records(adapter.context)
    )


def test_compilation_requires_private_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("RTX_EXPERT_CUTE_CACHE_DIR", raising=False)
    monkeypatch.setenv("RTX_CUTE_OBJECT_CACHE_DIR", str(tmp_path))
    tmp_path.chmod(0o755)
    with pytest.raises(PermissionError), compile_ahead():
        pytest.fail("should not start")


def test_shared_quota_factory_tracks_packed_and_direct_abi():
    from rtx._routing_hard import _quota_factory
    from rtx.autotune._compile_jobs import hard_routing

    cfg = RoutingKernelConfig(
        qb_backend="native_warp",
        segmented_quotas=True,
        quota_threshold=0,
        quota_threads=128,
        quota_cache_items=8,
        quota_early_exit=True,
    )
    tasks = list(hard_routing({"m": 2048, "n": 32, "k": 4, "repair_rounds": 32}, cfg))
    assert tasks[0] == Job(
        "routing_quota_cached",
        "compile_quota_cached",
        (8192, 32, 4, 128, 8, True, True),
    )
    assert _quota_factory(64, 16, 2, False, 8, 128, True) == (
        "routing_selection",
        "compile_quota",
        (64, 16, 2, 128, False),
    )
    assert [job.args[-1] for job in tasks if job.symbol == "compile_condition"] == [
        32,
        16,
    ]


def test_expert_jobs_match_runtime_plan_and_exclude_vendor_factories():
    from rtx._moe_execution import layout, plan
    from rtx.autotune._compile_jobs import experts
    from rtx.moe import DEFAULT_MOE_CONFIG, _config_key

    shape = (4096, 2048, 32, 768, 6, 256)
    c = DEFAULT_MOE_CONFIG
    consumed = set()
    for phase in ("forward", "backward"):
        key, *_ = layout(shape, _config_key(c), phase)
        builder, *_ = plan(key)
        consumed.update(Job(mod, sym, args) for mod, sym, args, _ in builder.steps)
    compiled = set(experts(shape, c, True))
    assert compiled <= consumed
    assert any(j.symbol == "compile_expert_packed_gemm" for j in compiled)
    assert all("bf16_dw" not in j.symbol for j in compiled)
