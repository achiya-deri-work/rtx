"""CPU contracts for the transformer autotuning workload matrix."""

import json
from types import SimpleNamespace

import pytest
import torch

from benchmarks import model_autotune as bench


@pytest.mark.parametrize("name", bench.MODELS)
def test_geometry_and_counts(name):
    spec = bench.MODELS[name]
    with torch.device("meta"):
        model = bench.Transformer(
            spec, mode="off", cache="unused", backend="mxfp8", policy=None, device="meta"
        )
    assert len(model.layers) == spec.depth
    counts = bench.counts(model, spec)
    if spec.experts:
        assert all(layer.ffn.shared_measurement_mode == "outer_capture" for layer in model.layers)
        assert spec.capacity * spec.experts == spec.tokens * spec.top_k
        assert spec.capacity % 32 == 0
        routed = sum(
            p.numel()
            for layer in model.layers
            for module in (layer.ffn.gate_up, layer.ffn.down)
            for p in module.parameters()
        )
        assert counts["active"] == counts["total"] - routed + routed * spec.top_k // spec.experts
    else:
        assert counts["active"] == counts["total"]
    if name == "moe1b":
        assert abs(counts["total"] / 1e9 - 1) < 0.01
        assert abs(counts["active"] / 1e8 - 1) < 0.01
    tables = bench.inputs(spec, "cpu")
    offsets = tables["cu_seqlens"]
    assert offsets.diff().tolist() == list(spec.lengths)
    assert tables["sin"].shape == (spec.tokens, spec.width // spec.heads // 2)
    assert tables["sin"][offsets[:-1]].count_nonzero() == 0


def test_coverage():
    specs = list(bench.MODELS.values())
    assert sum(not m.experts for m in specs) == 2
    assert {s.capacity for s in specs if s.experts} == {512, 1024, 2048}
    assert any(len(set(m.lengths)) > 1 for m in specs)
    assert any(m.causal and m.heads > m.kv for m in specs)
    anchor = bench.MODELS["moe768"]
    assert bench.families(anchor, "mxfp8") - bench.families(anchor, "nvfp4") == {
        "mxfp8_balanced_experts"
    }


def test_paired_ratios():
    groups = [{"order": "ABBA", "ms": [2 * t, t, t, 2 * t]} for t in (1, 2, 5)]
    groups.append({"order": "BAAB", "ms": [9, 1, 1, 9]})
    assert bench.summarize(groups, 4, 2)["speedup"] == 2


def test_warm_rejects_miss(monkeypatch, tmp_path):
    from rtx.autotune import winners

    monkeypatch.setattr(winners, "load_runtime_winner", lambda *a, **kw: None)

    def missing(spec, cache, *args):
        key = SimpleNamespace(relative_path="absent.json", family="mxfp8_self_attention")
        winners.load_runtime_winner(key, root=cache)

    monkeypatch.setattr(bench, "prepare", missing)
    with pytest.raises(RuntimeError, match="Missing or rejected"):
        bench.warm(bench.MODELS["dense512"], tmp_path, "mxfp8", bench.effort("quick"))


@pytest.mark.parametrize("reference", ["quick", "balanced"])
def test_suite_isolates_phases(monkeypatch, tmp_path, reference):
    commands = []

    def run(cmd, check):
        assert check
        commands.append(cmd)

    monkeypatch.setattr(bench.subprocess, "run", run)
    args = SimpleNamespace(
        model="moe1b",
        recipe="ordinary",
        control="off",
        backend="mxfp8",
        effort="thorough",
        gap=4,
        root=tmp_path,
        reference_root=tmp_path / reference,
        reference_effort=reference,
        eager=False,
    )
    (tmp_path / f"moe1b-mxfp8-verify-vs-{reference}.json").write_text(
        json.dumps(
            {
                "winners": {"router": {"id": "a", "confirmation": "deadline"}},
                "timing": {"speedup": 1.1},
            }
        )
    )
    (tmp_path / "moe1b-mxfp8-whole.json").write_text(
        json.dumps({"total": 100, "active": 10, "configs": {"router": "a"}})
    )
    bench.suite(args)
    assert [cmd[cmd.index("--phase") + 1] for cmd in commands] == ["prepare", "verify", "whole"]
    assert [f"--compare-{reference}" in cmd for cmd in commands] == [False, True, False]


def test_different_efforts_require_separate_roots(tmp_path):
    bench.check_effort(tmp_path, "quick", prepare=True)
    bench.check_effort(tmp_path, "quick")
    with pytest.raises(ValueError, match="separate root"):
        bench.check_effort(tmp_path, "thorough", prepare=True)
