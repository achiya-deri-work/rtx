import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from benchmarks.shortlist_pool import SHAPES, pool
from benchmarks.shortlist_runtime import PROBES
from benchmarks.shortlist_study import freeze, rank, replay, summarize
from rtx.autotune.adapters import make_mxfp8_fully_prequant_adapter
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.prior import FrozenPrior
from rtx.inference_autotune import _fully_prequant_variant
from rtx.kernels.mxfp8 import MXFP8Problem

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "autotune_priors/packed_gemm_5090_retrieval.json"


@pytest.mark.parametrize("family", ["qk", "gemm"])
def test_disjoint_frozen_samples(family):
    shapes = SHAPES[family]
    for axis in (0, 1):
        assert {s[axis] for s in shapes["train"]}.isdisjoint(s[axis] for s in shapes["test"])
    if family == "gemm":
        assert {s[2] for s in PROBES}.isdisjoint(s[2] for split in shapes.values() for s in split)
    for shape in shapes["test"]:
        spec = pool(family, shape)
        assert spec == pool(family, shape)
        assert sorted(spec["order"]) == list(range(len(spec["candidates"])))
        assert all(0 < c["probability"] <= 1 for c in spec["candidates"])


def test_no_refitting_after_holdout(tmp_path):
    (tmp_path / "pools.json").write_text("{}")
    (tmp_path / "test-00.json").write_text("{}")
    with pytest.raises(FileExistsError):
        freeze(tmp_path, "qk")


def test_portfolio_filters_unavailable_preserves_opening():
    spec = dict(shape=[20, 4, 64], candidates=[dict(id=i) for i in range(6)])
    donors = [([160, 4, 64], [3, 2]), ([16, 4, 64], [100, 4, 1, 5, 4])]
    assert rank("retrieval", donors, "qk", spec) == [0, 1, 4, 5, 3, 2]


def row(first, second):
    return dict(seconds=.25, peak_bytes=1, first=dict(ms=first, stationary=True),
                second=dict(ms=second, stationary=True))


def test_budget_includes_ranking_and_never_uses_future_labels():
    rows = [row(1, 4), row(2, 1), row(.5, .8)]
    choice = dict(seconds=.1, order=[0, 1, 2])
    a = replay(rows, choice, seconds=.75)
    assert a["builds"] == 2 and a["seconds"] == pytest.approx(.6)
    assert a["selected"] == 0 and a["regret_pct"] == pytest.approx(400)
    assert a["first_within_s"] is None and a["opportunity_pct"] == pytest.approx(25)
    assert a == replay(rows, choice, builds=2)
    assert replay(rows, choice, builds=3)["first_within_s"] == pytest.approx(.85)
    with pytest.raises(ValueError):
        replay(rows, dict(choice, order=[0, 2, 1]), builds=2)
    with pytest.raises(ValueError):
        replay(rows, dict(choice, order=[0, 1, 1]), builds=2)


def test_unstable_confirmation_is_a_miss_not_a_reselection():
    rows = [row(1, 1), row(2, 2)]
    rows[0]["second"]["stationary"] = False
    choice = dict(seconds=.1, order=[0, 1])
    check = replay(rows, choice, builds=2)
    assert check["selected"] == 0 and check["ms"] is None
    empty = replay(rows, choice, seconds=.2)
    assert empty["builds"] == 0
    stats = summarize([empty, check])
    assert stats["missing"] == stats["n"] == 2 and stats["mean"] is None
    rows[0]["first"]["stationary"] = False
    assert replay(rows, choice, builds=2)["selected"] == 1


def test_opt_in_gemm_portfolio_is_scoped_and_soft():
    with pytest.raises(ValueError, match="research-only"):
        FrozenPrior.load(ARTIFACT)
    prior = FrozenPrior.load(ARTIFACT, research=True)
    bundle, = prior.document["bundles"].values()
    device = bundle["scope"]["device"]
    shape = PROBES[4]
    spec = pool("gemm", shape)
    adapter = make_mxfp8_fully_prequant_adapter(MXFP8Problem(*shape), None, device=device, regime="hot")
    adapter.initial_config = adapter.deserialize(spec["candidates"][0]["config"])
    donors = prior.retrieval(adapter)
    assert len(donors) == 2
    assert {c.gemm.mma_schedule for c in donors} == {"pingpong", "interleaved"}
    assert all(c.operand_scale_layouts == ("row_major", "row_major") for c in donors)
    old = adapter.rejection_fn
    adapter.rejection_fn = lambda c: ("invalid", "test") if c == donors[0] else old(c)
    assert prior.retrieval(adapter) == [donors[1]]
    base = adapter.context
    for change in (dict(device=dict(device, name="other")), dict(regime="rotate"),
                   dict(workload=dict(base.workload, n=3072)), dict(workload=dict(base.workload, m=513))):
        adapter.context = replace(base, **change)
        assert not prior.retrieval(adapter)
    adapter.context = base
    adapter.initial_config = donors[1]
    assert not prior.retrieval(adapter)


def test_graph_winner_partition_and_host_compatibility():
    host = AutotunePolicy.preset("quick")
    graph = replace(host, forward_measurement_mode="cuda_graph")
    assert _fully_prequant_variant("a", "b", None) == _fully_prequant_variant("a", "b", host) == "x-a_w-b"
    assert _fully_prequant_variant("a", "b", graph) != _fully_prequant_variant("a", "b", host)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_inference_graph_validation_and_replay():
    from rtx.inference_experiments import FullyPrequantBenchmarkHarness, FullyPrequantGraphEvaluator
    from rtx.prequant_experiments import BenchmarkProtocol, ShapeSpec
    from rtx.configs import MXFP8FullyPrequantConfig

    harness = FullyPrequantBenchmarkHarness(ShapeSpec(512, 512, 512), "hot", BenchmarkProtocol())
    evaluator = FullyPrequantGraphEvaluator(harness, AutotunePolicy.preset("quick", forward_measurement_mode="cuda_graph"))
    config = MXFP8FullyPrequantConfig()
    validated = evaluator(config, validate_only=True)
    assert validated.metadata["validation_only"] and not validated.timing_eligible
    outcome = evaluator(config)
    assert outcome.status == "ok", outcome.error
    assert outcome.metadata["measurement_mode"] == "cuda_graph"
    assert len(outcome.timings_ms) == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_graph_cache_and_fullgraph(tmp_path):
    import rtx
    from rtx.configs.inference import canonical_packing_quant

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    policy = AutotunePolicy.preset("quick", max_trials=4, prior_artifact=str(ARTIFACT),
        prior_search="retrieval", initial_neighborhood_trials=1, allow_research_prior=True,
        forward_measurement_mode="cuda_graph")
    quant = canonical_packing_quant("row_major")
    torch.manual_seed(184)
    with torch.inference_mode():
        w = rtx.quantize_mxfp8(torch.randn(768, 896, device="cuda", dtype=torch.bfloat16), config=quant)
        layer = rtx.MXFP8Linear(896, 768, packed_weight=w, autotune="cache",
                                tuning_policy=policy, autotune_cache_dir=tmp_path)
        compiled = torch.compile(layer, fullgraph=True, dynamic=False)
        for _ in range(2):
            x = rtx.quantize_mxfp8(torch.randn(3072, 896, device="cuda", dtype=torch.bfloat16), config=quant)
            expected = rtx.mxfp8_linear(x, w, autotune="off")
            actual = rtx.mxfp8_linear(x, w, autotune="balanced", tuning_policy=policy,
                                      autotune_cache_dir=tmp_path)
            torch.testing.assert_close(actual, expected, rtol=.008, atol=.005)
            torch.testing.assert_close(compiled(x), actual, rtol=0, atol=0)
    log, = tmp_path.rglob("observations.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len({r["config_id"] for r in rows}) == 4
    assert all(r["outcome"]["metadata"]["measurement_mode"] == "cuda_graph" for r in rows)


def test_qk_wide_opening_only_reorders_measured_family():
    from rtx.autotune.qk_prologue import _backward_opening, _backward_candidates

    name = "NVIDIA GeForce RTX 5090"
    workload = dict(state="dense", grad_mask=3, round_dy=False)
    x = torch.empty(5120, 10, 64, device="meta", dtype=torch.bfloat16)
    tensors = (x, x, *([None]*7))
    base = _backward_candidates(*x.shape)
    order = _backward_opening(base, tensors, workload, name)
    assert order == tuple(base[i] for i in [0, 1, 3, 4, 2, *range(5, len(base))])
    assert _backward_opening(base, tensors, workload, "other GPU") == base
    for change in (dict(state="mxfp8_input"), dict(grad_mask=1), dict(round_dy=True)):
        assert _backward_opening(base, tensors, dict(workload, **change), name) == base
    assert _backward_opening(base, (*tensors[:8], x), workload, name) == base


def test_published_measurements_replay(tmp_path):
    import gzip
    from benchmarks.shortlist_pool import digest
    from benchmarks.shortlist_study import score
    from benchmarks.shortlist_runtime import export
    from benchmarks.model_autotune import summarize as paired

    with gzip.open(ROOT / "docs/shortlist_study_5090.json.gz", "rt") as stream:
        archive = json.load(stream)
    for family in ("qk", "gemm"):
        folder = tmp_path / family
        folder.mkdir()
        for name, data in archive[family].items():
            (folder / f"{name}.json").write_text(json.dumps(data))
        report = score(folder, family)
        assert report == archive[family]["report"]
        for key, run in archive[family].items():
            if key.startswith("paired-"):
                assert run["report"] == digest(report)
    export(tmp_path / "gemm", tmp_path / "prior.json")
    assert json.loads((tmp_path / "prior.json").read_text()) == json.loads(ARTIFACT.read_text())
    for mode, cases in archive["runtime"].items():
        assert [tuple(r["arms"]["quick"]["shape"]) for r in cases] == list(PROBES)
        for record in cases:
            if "paired" not in record and mode == "repeat":
                continue
            timing = record["paired"]
            assert paired(timing["groups"], 4, timing["repeats"])["speedup"] == pytest.approx(timing["speedup"])
    qk = archive["qk"]
    results = []
    for i, item in enumerate(qk["challenge"]["shapes"]):
        data = qk[f"challenge-{i:02d}"]
        assert data["pool"] == digest(item["spec"])
        results.append(replay(data["rows"], dict(seconds=0., order=item["orders"]["wide"]), builds=4))
    assert summarize(results)["within"] == 12
