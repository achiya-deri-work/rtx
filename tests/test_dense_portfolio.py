"""CPU contract checks for the role-balanced search and export plan."""

import random
from collections import Counter
from dataclasses import asdict, replace
from types import SimpleNamespace as NS

import pytest

from benchmarks.acquisition_cohort import dense_plan, plan
from benchmarks.dense_portfolio import ROLES, CoverageScheduler, DensePortfolio
from benchmarks.interaction_cohort import models
from rtx.autotune import mlp
from rtx.autotune._compile_jobs import dense_derivative, jobs
from tests.test_shared_vector_pack import adapter_for, fake_device


def opens(monkeypatch, state):
    fake_device(monkeypatch)
    a = adapter_for(6144, 768, 2304, state)
    seeds = mlp.mlp_structural_seeds(a, "mxfp8", "train")
    eligible = [
        c
        for c in seeds
        if c.gate_backend == "prequant"
        and c.down_backend == "prequant"
        and a.rejection(c) is None
    ]
    pp = next(
        c
        for c in eligible
        if c.gate_prequant.gemm.mma_schedule == c.down_gemm.mma_schedule == "pingpong"
    )
    other = next(
        c
        for c in eligible
        if c.gate_prequant.gemm.mma_schedule
        == c.down_gemm.mma_schedule
        == "interleaved"
    )
    return a, [NS(config=c, config_id=a.config_id(c)) for c in (pp, other)]


@pytest.mark.parametrize("state", ["recompute", "mxfp8"])
def test_roles_use_distinct_legal_configs(monkeypatch, state):
    a, parents = opens(monkeypatch, state)
    h = NS(current=parents, seen_ids={p.config_id for p in parents})
    portfolio = DensePortfolio()
    scheduler = CoverageScheduler(NS(select=lambda *args: "ordinary"), portfolio)
    rng = random.Random(0)
    args = (["grouped_mutation"], {"grouped_mutation": NS(unavailable_until=0)}, 7)
    for role in ROLES:
        assert scheduler.select(*args) == "grouped_mutation"
        choices = portfolio.propose(a, parents, h, rng)
        assert choices and len(choices) <= 6
        for p in choices:
            assert p.metadata["probe"] == role
            assert a.rejection(p.config) is None
            assert a.deserialize(a.serialize(p.config)) == p.config
            assert a.config_id(p.config) not in h.seen_ids
            assert p.parent_config_id in {x.config_id for x in parents}
        if role in ("gate_dw", "down_dw"):
            assert any(c.coordinate.startswith("split") for c in choices)
        if role == "gate_forward":
            assert any(
                p.config.gate_prequant.gemm.mma_schedule == "interleaved"
                for p in choices
            )
        if role == "geometry":
            assert all(c.coordinate.endswith("gemm_geometry") for c in choices)
        if role == "packing" and state == "recompute":
            assert any(
                c.config.gradient_quantization == "recompute_both"
                and c.config.gate_backward.dx.gemm.mma_schedule == "pingpong"
                for c in choices
            )
        if role == "pipeline":
            originals = {p.config_id: p.config for p in parents}
            assert all(
                c.config.recompute.gemm.stages
                != originals[c.parent_config_id].recompute.gemm.stages
                for c in choices
            )
            assert any(
                c.coordinate.endswith(("pipeline", "gemm_stages")) for c in choices
            )
        h.seen_ids.add(a.config_id(choices[0].config))
    assert scheduler.select(*args) == "ordinary"
    assert portfolio.attempts == Counter(ROLES)
    assert all(
        p["raw"] == p["legal"] + p["duplicates"] + p["rejected"]
        for p in portfolio.audit
    )


@pytest.mark.parametrize("state", ["recompute", "mxfp8"])
def test_derivative_signature_tracks_actual_changes(monkeypatch, state):
    a, parents = opens(monkeypatch, state)
    c = parents[0].config
    w = a.context.workload
    *quant, job = dense_derivative(w, c)
    assert len(quant) == (1 if c.recompute.quant_launches == "dual" else 2)
    assert job.symbol == "compile_prequant_glu_derivative"
    assert job.args[3] == (state == "recompute")
    assert job.args[5] == (state == "mxfp8" and c.saved_gate_quant)
    assert job.args[9] == job.args[5]
    assert job.args[11] == (
        job.args[5] and c.gate_backward.dx.quant_a.scale_layout == "mma128"
    )
    assert job.args[12] == (
        job.args[5] and c.gate_backward.dw.quant_a.scale_layout == "mma128"
    )
    r = replace(
        c,
        recompute=replace(
            c.recompute, gemm=replace(c.recompute.gemm, producer_registers=56)
        ),
    )
    old, new = set(jobs(a.context, c)), set(jobs(a.context, r))
    assert old - new == {job}
    assert len(new - old) == 1
    assert not list(dense_derivative({**w, "phase": "forward"}, c))
    assert not list(dense_derivative(w, replace(c, recompute_backend="onchip")))


def test_fused_gradients_have_different_export_keys(monkeypatch):
    a, parents = opens(monkeypatch, "recompute")
    c = parents[1].config
    variants = [
        a.update_fn(c, axis, value)
        for axis, value in (
            ("gradient_quantization_path", "recompute"),
            ("hidden_quantization_path", "recompute"),
            ("gradient_quantization_path", "recompute_both"),
        )
    ]
    for v in variants:
        assert a.rejection(v) is None
    keys = [list(dense_derivative(a.context.workload, v))[-1].args for v in variants]
    assert [(k[3:7], k[9]) for k in keys] == [
        ((True, True, True, False), False),
        ((True, True, True, True), False),
        ((True, True, True, True), True),
    ]


def test_focused_pairs_have_no_holdout_rows():
    manifest = dense_plan(plan([asdict(s) for s in models()]))
    assert sum(map(len, manifest["tasks"].values())) == 24
    sub = dense_plan(manifest, followup=True)
    for board, tasks in sub["tasks"].items():
        assert len(tasks) == 2 and all(
            task in manifest["tasks"][board] for task in tasks
        )
    for tasks in manifest["tasks"].values():
        for a, b in zip(tasks[::2], tasks[1::2], strict=True):
            assert a["index"] == b["index"]
            assert {a["arm"], b["arm"]} == {"current", "acquisition"}
            assert manifest["models"][a["index"]]["split"] == "train"


def test_replay_evidence_requires_promotions_and_mirrored_blocks():
    from benchmarks.dense_report import ORDERS, verify_replay

    runs = [{"promoted": "left"}, {"promoted": "right"}]
    groups = [
        [
            {"arm": arm, "eligible": True, "ms": 2.0 if arm == "A" else 1.0}
            for arm in order
        ]
        for order in ORDERS
    ]
    data = {
        "picks": ["left", "right"],
        "groups": groups,
        "gain": 2.0,
        "ratios": [2.0] * 4,
        "result": "learned",
    }
    assert verify_replay(data, runs)["gain"] == 2.0
    with pytest.raises(ValueError, match="incomplete"):
        verify_replay({**data, "groups": groups[:3]}, runs)
    with pytest.raises(ValueError, match="mismatched"):
        verify_replay({**data, "picks": ["left", "other"]}, runs)
    with pytest.raises(ValueError, match="inconsistent"):
        verify_replay({**data, "gain": 3.0}, runs)
    groups[0][0]["eligible"] = False
    with pytest.raises(ValueError, match="inconsistent"):
        verify_replay(data, runs)
