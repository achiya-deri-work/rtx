import json
import math
import time
from concurrent.futures import Future
from dataclasses import asdict, replace
from importlib import import_module
from types import SimpleNamespace as NS

import pytest

from benchmarks.acquisition_cohort import (
    architecture,
    geometries,
    plan,
    preflight,
    task_name,
)
from benchmarks.acquisition_index import validate
from benchmarks.interaction_cohort import models
from benchmarks.search_acquisition import Acquisition, expected_gain
from benchmarks.search_cost import footprint
from benchmarks.search_rules import applicable, library, propose
from rtx.autotune._compile_jobs import Job
from rtx.autotune.core import Proposal
from rtx.autotune.routing import make_routing_adapter


def adapter():
    return make_routing_adapter(
        16384,
        16,
        4,
        None,
        device={"multiprocessor_count": 170, "uuid": "home", "capability": [12, 0]},
    )


def test_atomic_transition_requires_matched_parent_and_repeated_confirmation():
    a = adapter()
    row = {
        "edits": {"qb_threads": 256, "quota_early_exit": True},
        "changes": {"qb_threads": [128, 256], "quota_early_exit": [False, True]},
        "source": "base",
        "gpu": "home",
        "family": a.context.family,
        "workload": a.context.workload,
        "strict": True,
        "strong": False,
        "seed": 1,
    }
    rows = [row, dict(row)]
    assert not library({"records": rows})
    rows.append({**row, "seed": 2, "strict": False})
    assert not library({"records": rows})
    rows[-1]["strict"] = True
    rules = library({"records": rows})
    ranked = applicable(a.context, rules)
    parent = NS(
        config=replace(a.initial_config, qb_backend="native_warp"), config_id="a"
    )
    (p,) = propose(a, [parent], ranked, set())
    assert not p.metadata["transfer"]
    assert p.config.qb_threads == 256 and p.config.quota_early_exit
    assert not propose(a, [parent], ranked, {a.config_id(p.config)})
    parent.config = replace(parent.config, qb_threads=64)
    assert not propose(a, [parent], ranked, set())
    other = replace(a.context, device={**a.context.device, "uuid": "laptop"})
    assert not applicable(other, rules)
    assert applicable(other, rules, transfer=True)[0][0][1] is False
    far = replace(a.context, workload={**a.context.workload, "m": 256})
    assert not applicable(far, rules, transfer=True)
    rules[0]["changes"]["qb_threads"][1] = 123
    assert not propose(a, [NS(config=a.initial_config, config_id="x")], ranked, set())


def test_trace_distinguishes_queued_ready_and_reused(monkeypatch):
    mod = import_module("rtx.autotune.compile_ahead")

    class Worker:
        def __init__(self, target):
            self.channel = self

        def run(self, job):
            return {"builds": 1}, None

        def close(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(mod, "_Worker", Worker)
    monkeypatch.setattr(mod, "jobs", lambda ctx, c: [Job("test", c, ())] * 2)
    pool = mod._Pool(1, 1, None)
    pool.trace = []
    try:
        pool.prepare(None, "first", ["next"])
        for f in pool.pending.values():
            f.result()
        pool.prepare(None, "next")
    finally:
        pool.close()
    assert [(r["new"], r["ready"], r["jobs"]) for r in pool.trace] == [
        (1, 0, [0]),
        (0, 1, [1]),
    ]
    assert [j["prefetch"] for j in pool.jobs_log.values()] == [False, True]
    assert all(
        j["submitted"] <= j["start"] <= j["end"] and j["used"]
        for j in pool.jobs_log.values()
    )


def test_incremental_cost_uses_queue_and_reuse():
    a = adapter()
    c = a.initial_config
    jobs, x = footprint(a.context, c, set())
    assert x["new"] == len(jobs) > 0
    policy = Acquisition.__new__(Acquisition)
    policy.a = a
    policy.seen_jobs = set()
    policy.pool = NS(pending={}, worker_count=2, jobs_log={})
    policy.cost = {"bias": 0.0, "trees": [], "probability": False}
    cold = policy.estimate(c)
    policy.pool.pending = {j: Future() for j in jobs}
    queued = policy.estimate(c)
    for f in policy.pool.pending.values():
        f.set_result(None)
    policy.seen_jobs.update(jobs)
    ready = policy.estimate(c)
    assert cold["seconds"] > queued["seconds"] > ready["seconds"]
    assert ready["reused"] == len(jobs) and not ready["fresh"]
    assert expected_gain(0, 1) == pytest.approx(1 / math.sqrt(2 * math.pi))
    assert expected_gain(-10, 0.1) < 1e-9


def test_reserve_and_plateau_stop_only_after_coverage():
    a = adapter()
    p = Acquisition.__new__(Acquisition)
    p.a = a
    p.started = time.monotonic()
    p.seconds = 1
    p.seen_jobs = set()
    p.stop = None
    p.last = p.low = p.overhead = 0
    p.log = []
    p.utility = lambda c: (1.0, 1.0)
    p.estimate = lambda c: {"seconds": 10.0, "fresh": 0}
    o = NS(
        outcome=NS(timing_eligible=True),
        score=1.0,
        config=a.initial_config,
        config_id="a",
    )
    h = NS(best=o, current=[o] * 7, seen_ids={"a"})

    def step():
        p.choose(
            "local", [Proposal(replace(o.config, qb_threads=256), "local")], h, None
        )

    step()
    assert p.stop is None
    h.current.append(o)
    step()
    assert p.stop == "forecast_exceeds_budget"
    p.seconds = 100
    p.stop = None
    h.current.extend([o] * 4)
    step()
    assert p.stop == "low_expected_gain"


def test_disjoint_collection_and_held_out_components():
    old = [asdict(s) for s in models()]
    manifest = plan(old)
    assert plan(old) == manifest
    preflight(manifest)
    entries = manifest["models"]
    train = [m["spec"] for m in entries if m["split"] == "train"]
    test = [m["spec"] for m in entries if m["split"] == "test"]
    assert len(train) == 48 and len(test) == 12
    assert len({architecture(m["spec"]) for m in entries}) == 60

    def physical(specs):
        return {
            (k, json.dumps(w, sort_keys=True))
            for s in specs
            for k, w in geometries(s).items()
        }

    assert not physical(test) & physical(old + train)
    for tasks in manifest["tasks"].values():
        assert len(set(map(task_name, tasks))) == len(tasks)
        assert all(entries[t["index"]]["split"] == "train" for t in tasks)
    with pytest.raises(ValueError, match="manifest"):
        validate({"task": None}, "board", {}, entries[-1], "digest", {})


def test_report_excludes_unevaluated_and_deadline_misses():
    import sqlite3

    from benchmarks.acquisition_index import SCHEMA
    from benchmarks.acquisition_report import report

    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    for arm in ("current", "acquisition"):
        db.execute(
            """INSERT INTO runs(run,board,family,arm,model,seconds,source,manifest,promoted)
                   VALUES (?,'home','dense',?,1,30,'code','plan','winner')""",
            (arm, arm),
        )
        db.execute(
            """INSERT INTO trials(run,seq,cid,at_s,eligible,ms,elapsed_s,wait_s,new_jobs)
                   VALUES (?,0,'winner',?,1,1,5,1,1)""",
            (arm, 31 if arm == "current" else 20),
        )
    for i, cid in enumerate(("winner", "not_run")):
        details = {"seconds": 4, "serial": 8, "wait": 2, "fresh": 1}
        db.execute(
            "INSERT INTO proposals VALUES('acquisition',?,?,?,1,?)",
            (i, i, cid, json.dumps(details)),
        )
    result = report(db)
    row = result["by_device_family"]["home/dense"]
    assert not result["screening_pairs"]
    assert (
        row["measured_choices"] == 1 and row["mae_s"] == 1 and row["serial_mae_s"] == 3
    )
    db.close()
