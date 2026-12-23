from random import Random
from threading import Event
from types import SimpleNamespace

from rtx.autotune._compile_jobs import Job
from rtx.autotune._compile_preview import previews
from rtx.autotune._compile_queue import ExportQueue, concurrency
from rtx.autotune.bandit import ArmStatistics
from rtx.autotune.compile_ahead import _Pool
from rtx.autotune.core import Proposal, SearchHistory
from rtx.autotune.effort import ProgressiveBanditScheduler
from rtx.autotune.sampling import StructuralSearch


def test_lookahead_clones_bandit_rng_and_history():
    rng = Random(91)
    state = rng.getstate()
    history = SearchHistory(excluded_config_ids={"2"})
    stats = {"structural": ArmStatistics()}
    tuner = SimpleNamespace(
        adapter=SimpleNamespace(config_id=str, rejection=lambda c: None),
        scheduler=ProgressiveBanditScheduler(),
        strategies={"structural": StructuralSearch((1, 2, 3))},
    )
    assert list(previews(tuner, history, stats, rng, Proposal(1, "structural"), 4, 2)) == [
        (0, "structural", 3)
    ]
    assert stats["structural"] == ArmStatistics()
    assert history.seen_ids == {"2"} and rng.getstate() == state

    class External(StructuralSearch):
        def propose(self, *args):
            raise AssertionError("unexpected speculative proposal")

    tuner.strategies["structural"] = External((1, 2))
    assert not list(previews(tuner, history, stats, rng, Proposal(1, "structural"), 4, 2))


def test_required_export_overtakes_guesses():
    release = Event()
    started = Event()
    seen = []

    def run(name):
        seen.append(name)
        if name == "busy":
            started.set()
            assert release.wait(5)

    queue = ExportQueue(1, run)
    try:
        queue.enqueue("busy", (0, 0))
        assert started.wait(5)
        later = queue.enqueue("later", (2, -2))
        first = queue.enqueue("first", (2, -1))
        queue.promote("first")
        release.set()
        first.result(5)
        later.result(5)
    finally:
        release.set()
        queue.close()
    assert seen == ["busy", "first", "later"]


def test_auto_limits():
    assert [concurrency(24, 0, n, waste=0, seconds=30) for n in (2, 10, 24, 52)] == [4, 6, 8, 12]
    for load, waste, seconds in ((22, 0, 30), (0, .6, 30), (0, 0, .2)):
        assert concurrency(24, load, 60, waste=waste, seconds=seconds) == 4
    assert concurrency(2, 0, 12, waste=0, seconds=30) == 1


def test_shared_predictions_rank_before_individual_jobs(monkeypatch):
    from importlib import import_module

    module = import_module("rtx.autotune.compile_ahead")
    monkeypatch.setattr(module, "jobs", lambda context, config: [Job("m", j, ()) for j in config])
    monkeypatch.setattr(_Pool, "_export", lambda self, job: None)
    context = SimpleNamespace(family="dense")
    pool = _Pool(1, 3, None, speculate=True, advisor=lambda ctx, c: 2)
    try:
        forecast = [(0, "first", ("a", "shared")), (1, "second", ("b", "shared"))]
        pool.prepare(context, ("current",), forecast=forecast)
        assert [j.symbol for j in pool.pending] == ["current", "shared"]
        pool.prepare(context, ("shared",), forecast=forecast, deadline=0)
        assert pool.stats["forecast_hits"] == 1
        assert pool.stats["predicted"] == 1
        assert sum(pool.hits.values()) == 2
    finally:
        pool.close()


def test_direct_screens_exclude_initial_and_confirmation():
    from rtx.autotune.measurement import screen_against, timing_session
    from rtx.autotune.mlp import _direct_screen, _direct_screens
    from rtx.autotune.interleaved import remember_candidate

    with timing_session("mxfp8_recompute_mlp"):
        token = _direct_screens.set(True)
        try:
            assert not _direct_screen("outer_capture", "mxfp8")
            with screen_against(1.0):
                assert _direct_screen("outer_capture", "mxfp8")
                assert not _direct_screen("private_replay", "mxfp8")
                assert not _direct_screen("outer_capture", "bf16_gate")
            assert not _direct_screen("outer_capture", "mxfp8")
            cache = {}
            ref = SimpleNamespace(metadata={"direct_screen": True})
            remember_candidate(cache, None, [object()], ref, "initial")
            assert not cache
        finally:
            _direct_screens.reset(token)


def test_forecast_failure_does_not_skip_required_export(monkeypatch):
    from importlib import import_module

    module = import_module("rtx.autotune.compile_ahead")
    monkeypatch.setattr(module, "jobs", lambda ctx, c: [Job("test", c, ())])
    ready = Event()
    monkeypatch.setattr(_Pool, "_export", lambda self, job: ready.set())

    def broken():
        raise ValueError("bad prediction")
        yield

    pool = _Pool(2, 3, None, speculate=True)
    try:
        pool.prepare(SimpleNamespace(family="test"), "required", forecast=broken())
        assert ready.is_set()
        assert pool.stats["plan_errors"] == 1
    finally:
        pool.close()


def test_backward_quant_factories_follow_operand_orientation():
    from rtx.autotune._compile_jobs import _backward_quant
    from rtx.kernels.mxfp8_bwd import DEFAULT_MXFP8_BWD_CONFIG as plan
    from dataclasses import replace

    jobs = list(_backward_quant(replace(plan, quant_schedule="shared_g_quad"), 256, 128, 64))
    assert jobs[0].args[:6] == (256, 64, 128, 128, 64, 256)
    assert dict(jobs[0].kwargs) == {"shared_g": True}
    dual = replace(plan, quant_schedule="per_matmul",
                   dx=replace(plan.dx, quant_launches="dual"),
                   dw=replace(plan.dw, quant_launches="dual"))
    jobs = list(_backward_quant(dual, 256, 128, 64))
    assert [job.args[:3] for job in jobs] == [(256, 64, 128), (128, 64, 256)]
    assert dict(jobs[1].kwargs)["a_orientation"] == plan.dw.a_orientation
