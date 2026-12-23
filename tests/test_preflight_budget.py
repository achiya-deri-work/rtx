import json
from types import SimpleNamespace

import pytest
import torch

from benchmarks.shortlist_overlap import analyze
from rtx.autotune import transformer as block
from rtx.autotune.core import stable_id
from rtx.autotune.effort import AutotunePolicy


def test_deadline_is_optional_and_only_caps_components():
    p = AutotunePolicy.preset("quick")
    assert block._component_policy(p, None) is p
    assert block._component_policy(p, 300) == p
    assert block._component_policy(p, 12).max_seconds == 4
    for amount in (0, True, float("inf"), float("nan"), -1.0, "1"):
        with pytest.raises(ValueError, match="max_preflight_seconds"):
            block._component_policy(p, amount)


def test_partial_search_skips_losses_and_rechecks_winner(monkeypatch):
    captures = []
    comparisons = []
    clock = [0.0]
    bad = set()
    x = torch.ones(2, 3)
    policy = AutotunePolicy.preset("quick")

    def capture(plan, x, *args):
        i = plan.warps
        captures.append(i)
        clock[0] += 1.0
        return SimpleNamespace(index=i, replay=lambda: None), (x + int(i in bad),), 64

    def compare(a, b, **kwargs):
        comparisons.append((a.index, b.index))
        ratio = 1.1 if b.index == 1 else 0.9
        return {
            "median_us": {"A": 100, "B": 100 / ratio},
            "paired_speedup": ratio,
            "block_speedups": [ratio] * 4,
        }

    monkeypatch.setattr(block, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(block, "_capture", capture)
    monkeypatch.setattr(block, "compare", compare)

    def search(**kw):
        captures.clear()
        comparisons.clear()
        clock[0] = 0
        return block._search(
            lambda pair: block._FFN("recompute", warps=pair[1]),
            (1, 5),
            x,
            (),
            {},
            2,
            0,
            policy,
            4,
            **kw,
        )

    best, _, report = search(deadline=3.5)
    assert report["stopped"] and best == (0, 1)
    assert comparisons == [(0, 1), (1, 2)]
    rows = report["trials"]
    data = json.loads(json.dumps({"trials": rows, "digest": stable_id(rows)}))
    prev = block._restore_progress(data)
    best, _, report = search(previous=prev)
    assert best == (0, 1) and report["reused"] == 2 and not report["stopped"]
    assert captures == [0, 1, 3, 4] and comparisons == [(1, 3), (1, 4)]
    bad.add(1)
    best, _, report = search(previous=prev)
    assert best == (0, 0) and report["trials"][0]["reject"] == "numerics"
    assert (0, 2) in comparisons and report["reused"] == 0
    data["trials"][1]["pair"] = [0, 3]
    with pytest.raises(ValueError, match="invalid partial"):
        block._restore_progress(data)
    assert search(deadline=0.01)[2]["stopped"] and captures == [0]


def test_overlap_analysis_requires_serial_execution():
    def e(t, pid, event):
        return {"time": t, "pid": pid, "event": event, "wait_s": 0.1, "index": pid}

    events = [
        e(0, 1, "gpu_acquired"),
        e(1, 1, "start"),
        e(2, 1, "gpu_released"),
        e(3, 1, "compile_started"),
        e(4, 2, "gpu_acquired"),
        e(5, 2, "start"),
        e(6, 2, "gpu_released"),
        e(7, 2, "compile_started"),
        e(8, 1, "compile_finished"),
        e(9, 1, "gpu_acquired"),
        e(10, 1, "finish"),
        e(11, 1, "gpu_released"),
        e(12, 2, "compile_finished"),
        e(13, 2, "gpu_acquired"),
        e(14, 2, "finish"),
        e(15, 2, "gpu_released"),
    ]
    result = analyze(events)
    assert result["overlap_s"] == 1 and result["compile_s"] == 10
    assert result["wait_s"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="overlapping"):
        analyze([*events, e(1.1, 2, "gpu_acquired")])
    with pytest.raises(ValueError, match="incomplete"):
        analyze(events[:-1])


def test_sparse_cache_hit_derives_padded_shape_without_routing(monkeypatch, tmp_path):
    from rtx.autotune import moe
    from rtx.moe import DEFAULT_MOE_CONFIG

    x = torch.ones(33, 64)
    ffn = SimpleNamespace(
        config=DEFAULT_MOE_CONFIG,
        num_experts=8,
        top_k=2,
        router=SimpleNamespace(padding="auto"),
        gate_up=SimpleNamespace(weight=torch.empty(8, 256, 64)),
        down=SimpleNamespace(weight=torch.empty(8, 64, 128)),
    )

    def contract(operands, spec, training):
        ids, weights, inverse = operands[-3:]
        assert ids.shape == weights.shape == (8, 9)
        assert inverse.shape == (33, 2)
        assert training and spec["batch_contract"]["layout"] == "regular"
        return (), None, None, None

    monkeypatch.setattr(moe, "_contract", contract)
    monkeypatch.setattr(block, "load_runtime_winner", lambda *a, **kw: ffn.config)
    p = AutotunePolicy.preset("quick")
    assert block._sparse(x, None, ffn, p, tmp_path)[0].recipe == "experts"
    ffn.router.padding = "error"
    with pytest.raises(ValueError, match="not divisible"):
        block._sparse(x, None, ffn, p, tmp_path)


def test_replay_preflight_measurements():
    import gzip
    from pathlib import Path

    from benchmarks.model_autotune import summarize

    archive = Path(__file__).resolve().parents[1] / "docs/preflight_budget_5090.json.gz"
    data = json.loads(gzip.decompress(archive.read_bytes()))
    assert len(data["workers"]) == 8
    unstable = []
    for name, run in data["workers"].items():
        measured = analyze(run["events"])
        assert set(measured["shape_s"]) == set(range(8))
        for key in ("wait_s", "overlap_s", "lease_s", "compile_s", "compiles"):
            assert measured[key] == pytest.approx(run[key])
        assert (measured["overlap_s"] > 0) == (run["workers"] == 2)
        unstable.extend((name, i) for i in run["needs_recheck"])
    assert unstable == [("overlap-1-2b", 3)]
    original = data["workers"]["overlap-1-1b"]["results"][3]["winner"]
    assert all(d["winner"] == original for d in data["guards"].values())
    blocks = data["blocks"]
    for result in blocks.values():
        if "paired" in result:
            paired = result["paired"]
            assert paired == summarize(
                paired["groups"], paired["gap"], paired["repeats"]
            )
            assert (
                len(result["errors"]) == 2 and max(map(max, result["errors"])) <= 0.01
            )
            assert [s["name"] for s in result["control"]["stages"]] == ["_shortlists"]
    for key in ("moe512-capped/recovered", "dense512-capped/extended"):
        search = blocks[key]["stages"][-1]["report"]
        assert search["reused"] == 2 and not search["stopped"]
    assert blocks["moe512-capped/matched"]["matched_shared"]
