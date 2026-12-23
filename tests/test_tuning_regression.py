"""Regression benchmark integrity checks that do not require CUDA."""

from dataclasses import asdict

import pytest

from benchmarks import tuning_regression as bench


def test_panel_and_rotation():
    holdouts = set()
    for rotation in range(12):
        cases = bench.panel(rotation)
        assert len(cases) == 13
        for name in bench.suite.MODELS:
            assert cases[name].tokens != cases[name + "-alt"].tokens
        assert cases["moe512"].tokens == cases["moe512-skew"].tokens
        assert cases["moe512"].lengths != cases["moe512-skew"].lengths
        for key, spec in cases.items():
            if spec.experts:
                assert spec.capacity % 32 == 0
                assert spec.capacity * spec.experts == spec.tokens * spec.top_k
            assert 0 < spec.tokens <= 30720
            if "-rotate" in key:
                assert spec not in holdouts
                assert spec not in [v for k, v in cases.items() if "-rotate" not in k]
                holdouts.add(spec)
    assert len(holdouts) == 24


def row(ratios=(1.0, 0.96, 0.9)):
    arms = {}
    for name, ratio in zip(bench.ARMS, (1.0, *ratios), strict=True):
        arms[name] = {
            "compile_s": 2,
            "setup_s": 3,
            "memory": {"step_peak_bytes": 42},
            "relative_l2": [0.0] * 3,
            "changed_relative_l2": [0.0] * 3,
            "replay": [0.0] * 3,
        }
        if name != "off":
            groups = [
                {
                    "order": order,
                    "ms": [i * (ratio if v == "B" else 1.0) for v in order],
                }
                for i, order in enumerate(
                    ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"), 1
                )
            ]
            arms[name].update(
                timing={"groups": groups, "gap": 4, "repeats": 2},
                cold={"cold_seconds": 1.5},
            )
    return {
        "schema": bench.SCHEMA,
        "tokens": 2048,
        "arms": arms,
        "case": "dense512",
        "spec": asdict(bench.panel(0)["dense512"]),
        "env": {"gpu": "NVIDIA GeForce RTX 5090", "uuid": "A", "source": "new"},
        "gap_s": 4,
    }


def test_control_provenance_cannot_mix_independent_and_refined_arms():
    data = row()
    data["arms"]["quick"]["winners"] = {
        "mxfp8_recompute_mlp": {"id": "quick-plan", "confirmation": "complete"}}
    data["arms"]["balanced"]["cold"]["shared_quick_control"] = "quick-plan"
    with pytest.raises(ValueError, match="Quick control"):
        bench.score(data)
    data["arms"]["thorough"]["cold"]["shared_quick_control"] = "quick-plan"
    assert bench.score(data)["shared_quick_control"] == "quick-plan"
    data["arms"]["thorough"]["cold"]["shared_quick_control"] = "wrong"
    with pytest.raises(ValueError, match="Quick control"):
        bench.score(data)


def test_normalized_gap_includes_off_and_preserves_evidence():
    report = bench.score(row())
    assert report["best"] == "thorough"
    assert report["metrics"]["balanced"]["gap_pct"] == pytest.approx(
        100 * (0.96 / 0.9 - 1)
    )
    assert report["metrics"]["quick"]["flags"] == ["budget miss"]
    assert report["metrics"]["thorough"]["flags"] == []
    slower = bench.score(row((1.1, 1.2, 1.3)))
    assert slower["best"] == "off"
    assert "regression" in slower["metrics"]["quick"]["flags"]
    assert slower["metrics"]["off"]["gap_pct"] == 0


def test_noisy_gap_requests_review():
    r = row()
    last = r["arms"]["balanced"]["timing"]["groups"][-1]
    last["ms"] = [4 * (0.9 if x == "B" else 1) for x in last["order"]]
    flags = bench.score(r)["metrics"]["balanced"]["flags"]
    assert "spread" in flags and "review" in flags and "budget miss" not in flags


def test_corrupt_or_incomplete_runs_do_not_score():
    for change in ("nan", "missing", "order", "replay"):
        r = row()
        group = r["arms"]["thorough"]["timing"]["groups"][0]
        if change == "nan":
            group["ms"][0] = float("nan")
        if change == "missing":
            del r["arms"]["balanced"]
        if change == "order":
            group["order"] = "BAABABBA"
        if change == "replay":
            r["arms"]["quick"]["replay"][1] = 0.02
        with pytest.raises(ValueError):
            bench.score(r)


def put(root, device, data):
    path = root / device / data["case"]
    path.mkdir(parents=True, exist_ok=True)
    bench.write(path / "verified.json", data)


def test_report_history_and_provenance(tmp_path):
    put(tmp_path, "5090-0", row((0.91, 0.91, 0.9)))
    old = bench.report(tmp_path, 0)
    assert "dense512" not in old["pending"]["5090-0"]
    assert len(old["pending"]["5060-laptop"]) == 13
    current = row()
    current["env"]["source"] = "newer"
    put(tmp_path, "5090-0", current)
    score = bench.report(tmp_path, 0, old)
    flags = score["rows"]["5090-0/dense512"]["metrics"]["balanced"]["flags"]
    assert "historical regression" in flags
    put(tmp_path, "5090-1", current)
    with pytest.raises(ValueError, match="duplicate device"):
        bench.report(tmp_path, 0)


def test_cold_source_and_effort_validation(tmp_path):
    r = row()
    dest = tmp_path / "quick"
    dest.mkdir()
    bench.write(dest / "cold.json", {**r, "effort": "quick"})
    bench.cold_record(
        "dense512", bench.panel(0)["dense512"], tmp_path, "quick", r["env"]
    )
    with pytest.raises(ValueError, match="stale"):
        bench.cold_record("dense512", bench.panel(0)["dense512"], tmp_path, "quick", {})


def test_gate_requires_measured_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "bench",
            str(tmp_path),
            "--report-only",
            "--device",
            "5090-0",
            "--cases",
            "dense512",
            "--gate",
        ],
    )
    with pytest.raises(SystemExit):
        bench.main()
    put(tmp_path, "5090-0", row((0.91, 0.91, 0.9)))
    bench.main()
    put(tmp_path, "5090-0", row())
    with pytest.raises(SystemExit):
        bench.main()


def test_thorough_can_lose_to_a_cheaper_effort():
    metrics = bench.score(row((0.8, 0.81, 0.87)))["metrics"]
    assert "budget miss" in metrics["thorough"]["flags"]
    assert metrics["quick"]["gap_pct"] == 0


def test_interrupted_attempt_never_warms_retry(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    original = tmp_path / "quick" / "cache"
    original.mkdir(parents=True)
    (original / "winner").touch()
    monkeypatch.setenv("RTX_AUTOTUNE_CACHE_DIR", str(original))
    monkeypatch.setattr(bench, "observe", dict)
    monkeypatch.setattr(bench, "metadata", dict)
    for name in (
        "Stream",
        "synchronize",
        "reset_peak_memory_stats",
        "max_memory_allocated",
    ):
        monkeypatch.setattr(bench.torch.cuda, name, lambda: 0)
    monkeypatch.setattr(bench.torch.cuda, "stream", lambda _: nullcontext())
    paths = []

    def prepare(spec, cache, backend, policy):
        paths.append(cache)
        assert not any(cache.iterdir())
        return (SimpleNamespace(index=27),)

    monkeypatch.setattr(bench.suite, "prepare", prepare)
    spec = bench.panel(0)["dense512"]
    bench.cold("dense512", spec, tmp_path, "quick")
    data = bench.cold_record("dense512", spec, tmp_path, "quick", {})
    assert paths == [tmp_path / "quick" / data["cache"]]
    assert (original / "winner").is_file()
    with pytest.raises(FileExistsError):
        bench.cold("dense512", spec, tmp_path, "quick")


def test_direct_recheck_supersedes_estimate_and_rejects_stale_evidence(tmp_path):
    import hashlib

    data = row()
    put(tmp_path, "5090-0", data)
    run = tmp_path / "5090-0" / "dense512"
    path = run / "verified.json"
    record = {
        "record": hashlib.sha256(path.read_bytes()).hexdigest(),
        "arm": "balanced",
        "best": "thorough",
        "errors": [[0.0] * 3] * 2,
        "timing": row((1, 1.003, 1))["arms"]["balanced"]["timing"],
    }
    bench.write(run / "confirm-balanced.json", record)
    summary = bench.report(tmp_path, 0)
    metrics = summary["rows"]["5090-0/dense512"]["metrics"]
    assert metrics["balanced"]["flags"] == ["review"]
    assert metrics["balanced"]["direct_gap_pct"] == pytest.approx(0.3)
    record["timing"] = row((1, 1.085, 1))["arms"]["balanced"]["timing"]
    bench.write(run / "confirm-balanced.json", record)
    summary = bench.report(tmp_path, 0)
    assert (
        "confirmed"
        in summary["rows"]["5090-0/dense512"]["metrics"]["balanced"]["flags"]
    )
    put(tmp_path, "5090-0", row((1, 0.97, 0.9)))
    with pytest.raises(ValueError, match="stale confirmation"):
        bench.report(tmp_path, 0)
