"""Legality, branch coverage, replay and cached phase selection for K512."""

import json
from dataclasses import replace
from itertools import islice

import pytest
import torch

from rtx.autotune.eden_projection import (
    _direct_plans,
    _forward_only,
    tune_direct_projection,
)
from rtx.autotune.projection_pipeline import eligible, expand, features, mutations
from rtx.configs.projection_pipeline import FRONT_PACK, WARP_OUT, Pipeline, portfolio
from rtx.experimental_direct_projection import direct_projection

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_legal_pipeline_keys():
    p = Pipeline()
    for bad in (
        p.key + "_",
        p.key + "0",
        "pipe1_0",
        p.key.replace("joint", "joint_"),
        p.key.replace("_8_", "_08_"),
        None,
    ):
        with pytest.raises(ValueError):
            Pipeline.parse(bad)
    assert p.legal(4096, 512, 128)
    assert not p.legal(4096, 512, 127)
    assert replace(p, engine="ping").legal(8192, 512, 128)
    assert not replace(p, engine="async", stages=3).legal(4096, 512, 128)
    assert not replace(p, engine="async", pack="both").legal(4096, 512, 128)
    assert not replace(p, pack="x").legal(4096, 512, 128)
    assert not replace(p, engine="ping", slots=1).legal(8192, 512, 128)
    assert not replace(p, k=256).legal(4096, 512, 128)
    assert not replace(p, store_m=128).legal(4096, 512, 128)
    large = replace(p, engine="parallel", store_m=128)
    assert large.legal(4096, 512, 128) and large.overlay and large.smem == 72 * 1024
    assert p.gemm() == replace(p, pack="split", warps=4).gemm()
    assert p.gemm() != replace(p, pdl=0).gemm()


@pytest.mark.parametrize("m,n", [(4096, 512), (8192, 512), (4096, 1536)])
def test_portfolio(m, n):
    sms = 170
    schedules = list(islice(portfolio(m, n, sms), 128))
    assert len(set(schedules)) == 128
    assert all(Pipeline.parse(p.key) == p and p.legal(m, n, sms) for p in schedules)
    assert {p.stages for p in schedules} == {2, 3, 4}
    assert {p.k for p in schedules} == {128, 256}
    if m * n == 4096 * 512:
        assert {p.engine for p in schedules} == {
            "coop",
            "parallel",
            "async",
            "ping",
            "vector",
            "warp",
        }
        assert {p.pack for p in schedules} == {
            "joint",
            "split",
            "x",
            "w",
            "both",
            "front",
        }
        assert schedules[0].stages == 2 and schedules[0].unroll == 3
    else:
        assert all(p.engine == "ping" for p in schedules)
    axes, plans = _forward_only(*_direct_plans(m, 512, n, sms, False))
    _, choices = expand(axes, plans, m, n, sms, 32)
    assert set(plans).issubset(choices)
    for p in schedules[:4]:
        plan = replace(plans[0], fwd=p.key)
        assert eligible(plan, choices, m, n, sms)
        assert not eligible(replace(plan, prepack=True), choices, m, n, sms)
        assert features(plan)["pipeline.smem"] == p.smem
        for mutation in mutations(p):
            assert eligible(
                replace(plan, fwd=mutation.key), choices, m, n, sms
            ) == mutation.legal(m, n, sms)


@pytest.mark.parametrize("plan", [WARP_OUT, FRONT_PACK])
def test_warp_store_contract(plan):
    assert plan in islice(portfolio(4096, 512, 170), 4)
    assert plan.smem == 68 * 1024
    assert plan.gemm() == WARP_OUT
    for m, n, sms in [(4096, 512, 127), (512, 512, 170), (2048, 1024, 170)]:
        assert not plan.legal(m, n, sms)
    for key, bad in (
        ("pack", "split"),
        ("pdl", 0),
        ("slots", 2),
        ("warps", 8),
        ("k", 256),
    ):
        assert not replace(plan, **{key: bad}).legal(4096, 512, 170)
    assert not replace(plan, pack="joint" if plan == FRONT_PACK else "front").legal(
        4096, 512, 170
    )


@gpu
@pytest.mark.parametrize("plan", [WARP_OUT, FRONT_PACK])
def test_warp_store_compiled_training(plan):
    def call(x, w, path):
        return direct_projection(
            x,
            w,
            fwd=path,
            dx="coop_3",
            dw="64x64",
            parallel="dw_first",
            prepack=False,
        )

    fn = torch.compile(
        call, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    x, w, y = [
        torch.empty(n, 512, device="cuda", dtype=torch.bfloat16)
        for n in (4096, 512, 4096)
    ]
    x.requires_grad_()
    w.requires_grad_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.no_grad():
            x.normal_()
            w.normal_(std=0.02)
            y.normal_(std=0.01)
        # Inductor and eager draw from different stochastic rounding streams.
        for path in ("handoff_4", plan.key):
            torch.autograd.grad(fn(x, w, path), (x, w), y)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            z = fn(x, w, plan.key)
            grads = torch.autograd.grad(z, (x, w), y)
        for scale in (0.0, 0.25, 1.0):
            with torch.no_grad():
                x.normal_(std=scale)
                w.normal_(std=0.02)
                y.normal_(std=0.01)
            rng = torch.cuda.get_rng_state()
            ref = fn(x, w, "handoff_4")
            expected = torch.autograd.grad(ref, (x, w), y)
            after = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(rng)
            graph.replay()
            assert torch.equal(after, torch.cuda.get_rng_state())
            assert not torch.equal(after, rng)
            for a, b in zip((ref, *expected), (z, *grads), strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
def test_openings_and_replay():
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    original = x.clone(), w.clone()
    expected = direct_projection(x, w)
    plans = list(
        islice(
            portfolio(
                512, 512, torch.cuda.get_device_properties(0).multi_processor_count
            ),
            19,
        )
    )
    for p in plans:
        actual = direct_projection(x, w, fwd=p.key)
        assert torch.equal(expected, actual), p
    assert torch.equal(x, original[0]) and torch.equal(w, original[1])
    with pytest.raises(ValueError, match="BF16 saves"):
        direct_projection(x, w, fwd=plans[0].key, prepack=True)
    with pytest.raises(ValueError, match="Unsupported"):
        direct_projection(x, w, fwd=replace(plans[0], stages=5).key)


@gpu
def test_multi_wave_replay():
    # A persistent ping-pong grid must wrap. Exercise all store slots.
    x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1536, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    expected = direct_projection(x, w)
    for p in islice(portfolio(4096, 1536, 170), 6):
        assert torch.equal(expected, direct_projection(x, w, fwd=p.key)), p


@gpu
def test_cache_resume_and_pinning(tmp_path):
    torch.manual_seed(833)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn_like(x) * 0.02
    opts = {"output_dir": tmp_path, "prepack": False, "pipeline_search": True}
    state = torch.cuda.get_rng_state()

    def forward(count, refine=False):
        return tune_direct_projection(
            x, w, objective="forward", max_trials=count, refine=refine, **opts
        )

    cold = forward(3)
    hot = forward(3)
    assert (
        cold.evaluated_trials == 3
        and hot.evaluated_trials == 0
        and cold.config == hot.config
    )
    refined = forward(5, True)
    assert refined.evaluated_trials == 2
    pin = next(portfolio(512, 512, 170)).key
    result = tune_direct_projection(x, w, max_trials=3, fixed_fwd=pin, **opts)
    assert result.config.fwd == pin and not result.config.prepack
    assert torch.equal(state, torch.cuda.get_rng_state())
    obs = [
        json.loads(s)
        for s in (tmp_path / "observations.jsonl").read_text().splitlines()
    ]
    assert all(r["outcome"]["status"] == "ok" for r in obs)
    assert len({r["config"]["fwd"] for r in obs[:5]}) == 5
    assert all(r["config"]["fwd"] == pin for r in obs[5:])
    with pytest.raises(ValueError, match="pinned"):
        tune_direct_projection(x, w, prepack=True, fixed_fwd=pin, output_dir=tmp_path)


def test_resume_replays_both_original_donors():
    from types import SimpleNamespace

    from rtx.autotune.core import KernelContext
    from rtx.autotune.projection_pipeline import transferred

    ctx = KernelContext("direct_projection", 7, {"m": 4096, "phase": "forward"})
    adapter = SimpleNamespace(
        context=ctx,
        deserialize=lambda x: x["path"],
        config_id=str,
        rejection=lambda _: None,
    )

    def record(key, name, ms, m):
        return {
            "context_id": key,
            "family": ctx.family,
            "kernel_revision": 7,
            "features": {**ctx.features(), "context.workload.m": m},
            "config": {"path": name},
            "outcome": {"status": "ok", "median_ms": ms},
        }

    records = [record("neighbor", "a", 1, 5120), record("neighbor", "b", 2, 5120)]
    store = SimpleNamespace(records=lambda _: iter(records))
    assert transferred(adapter, store) == ["a", "b"]
    records.extend(
        [
            record(ctx.identifier, "control", 5, 4096),
            record(ctx.identifier, "a", 1, 4096),
            record("later", "c", 0.9, 4224),
        ]
    )
    assert transferred(adapter, store) == ["a", "b"]


def test_slow_vector_seed_does_not_hide_wider_store():
    from types import SimpleNamespace

    from rtx.autotune import projection_pipeline as pp
    from rtx.autotune.core import SearchHistory
    from rtx.autotune.outcomes import TrialOutcome

    axes, plans = _forward_only(*_direct_plans(4096, 512, 512, 170, False))
    _, choices = pp.expand(axes, plans, 4096, 512, 170, 64)
    adapter = SimpleNamespace(
        config_id=lambda p: p.fwd,
        rejection=lambda p: None if pp.eligible(p, choices, 4096, 512, 170) else "bad",
    )

    h = SearchHistory(active_context_id="target")
    search = pp.PipelineSearch(choices, [])

    def measure(c, ms):
        h.observations.append(
            SimpleNamespace(
                context_id="target",
                config_id=c.fwd,
                config=c,
                score=ms,
                outcome=TrialOutcome("ok", median_ms=ms),
            )
        )

    measure(choices[0], 1.2)
    for _ in range(63):
        (proposal,) = search.propose(adapter, h, None, 1)
        c = proposal.config
        assert c.fwd not in h.seen_ids
        if len(h.seen_ids) % 3 == 0:
            assert proposal.metadata["reason"] == "portfolio"
        ms = 1.2
        if c.fwd.startswith(pp.PREFIX):
            p = pp.Pipeline.parse(c.fwd)
            if p.engine == "coop" and p.pack == "joint":
                ms = 1.0
            if p.engine == "vector" and p.store_n == 8:
                ms = 0.8
        measure(c, ms)
    assert min(r.score for r in h.current) == 0.8


def test_warp_out_measurement_records(tmp_path):
    from benchmarks.report_projection_warp_out import ROOT, rebuild

    rebuild(ROOT, tmp_path)
    for name in ("screens.csv", "paired.csv", "nodes.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


def test_front_pack_measurements(tmp_path):
    from benchmarks.report_projection_turns import ROOT, rebuild

    rebuild(ROOT, tmp_path)
    for name in ("screens.csv", "paired.csv", "nodes.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()
