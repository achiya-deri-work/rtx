"""Independent training controls and E128 evaluation policy tests."""

import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from benchmarks import probe_situ_shared_rht as probe
from benchmarks import report_situ_holdout as report
from benchmarks.archive_sources import same_sources
from benchmarks.plot_situ_holdout import build

task = report.task


def test_holdout_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(task, "END", 4)
    monkeypatch.setattr(task, "BATCH", 2)
    monkeypatch.setattr(task, "LENGTH", 3)
    p = tmp_path / "tokens.npy"
    data = np.arange((4 + 32) * 2 * 4)
    np.save(p, data)
    streams = [task.arrays(s, p) for s in task.SEEDS]
    for x in streams:
        np.testing.assert_array_equal(np.sort(x["train"].flatten()), data[:32])
        np.testing.assert_array_equal(x["adjacent"].flatten(), data[32:160])
        np.testing.assert_array_equal(x["primary"].flatten(), data[160:])
        assert (np.diff(x["train"], axis=-1) == 1).all()
    assert len({task.digest(x["train"]) for x in streams}) == 3
    np.save(p, data[:-1])
    with pytest.raises(ValueError, match="Overlapping"):
        task.arrays(721, p)
    with pytest.raises(ValueError, match="independent"):
        task.permutation(711)


def test_round_up_comparison():
    rows = [
        {
            "opt": "muon",
            "seed": 721,
            "step": i * 100,
            "packed_elapsed_gpu_s": i * 2,
            "baseline_elapsed_gpu_s": i * 3,
            "packed_val_loss": 0.9,
            "baseline_val_loss": 1,
            "packed_val_accuracy": 0.51,
            "baseline_val_accuracy": 0.5,
        }
        for i in range(1, 7)
    ]
    out = list(report.matched_time(rows))
    assert [r["baseline_step"] for r in out] == [200, 200, 300, 400, 400]
    assert all(r["accuracy_delta_pp"] == pytest.approx(1) for r in out)
    assert all(r["loss_delta"] == pytest.approx(-0.1) for r in out)


@pytest.mark.parametrize(
    "key", ["init", "scores", "history", "repairs", "clock", "hash"]
)
def test_reject_invalid_pair(key):
    d = report.load(task.ROOT / "muon721.json")
    if key == "init":
        d["init"] = "0000"
    elif key == "scores":
        d["records"][-1]["packed"]["scores"].pop("adjacent")
    elif key == "history":
        d["history"]["baseline"][5][0] = float("nan")
    elif key == "repairs":
        d["repairs"] = [[101, 1]]
    elif key == "clock":
        d["records"][0]["baseline"]["steps"] = 100
    else:
        d["hashes"]["primary"] = d["hashes"]["train"]
    with pytest.raises(AssertionError):
        report.audit(d, "muon", 721, archived=True)


def test_reproduction(tmp_path):
    for opt in report.OPTS:
        for seed in task.SEEDS:
            name = f"{opt}{seed}.json"
            (tmp_path / name).write_bytes((task.ROOT / name).read_bytes())
    build(tmp_path)
    for file in (
        "summary.csv",
        "scores.csv",
        "trajectory.csv",
        "timing.csv",
        "matched_time.csv",
        "index.html",
    ):
        assert (tmp_path / file).read_bytes() == (task.ROOT / file).read_bytes()
    (tmp_path / "muon723.json").unlink()
    with pytest.raises(FileNotFoundError):
        report.report(tmp_path)


def test_paired_rht_observations():
    for reverse in (False, True):
        order = list(probe.order(reverse))
        assert Counter(order) == {(g, k): 4 for g in range(4) for k in probe.ARMS}
        rows = [
            {
                "arm": k,
                "group": g,
                "us": {"resident": 9, "separate": 15, "fused": 10}[k],
            }
            for g, k in order
        ]
        out = probe.summarize(rows)
        assert out["resident_saved_us"] == [1] * 4
        assert out["separate_saved_us"] == [-5] * 4


@pytest.mark.parametrize("i", (0, 1))
@pytest.mark.parametrize("live", [False, True])
def test_weight_transform_grid(i, live):
    folder = task.ROOT.parent / "banks" / "shared_rht"
    if live:
        folder = folder / "refresh"
    d = report.load(folder / f"gpu{i}.json")
    pair = report.load(task.ROOT / f"{report.OPTS[i]}721.json")
    assert d["device"] == pair["device"] and d["torch"] == pair["torch"]
    if live:
        assert same_sources(
            d["sources"],
            probe.sources(),
            "afae542430fc4b66341e4111cbc974afd0ec03c49999b95655802e2ca7108b3e",
        )
    else:
        raw = json.dumps(d["sources"], sort_keys=True).encode()
        assert (
            hashlib.sha256(raw).hexdigest()
            == "e1d94503c6d2ac25dae4fe2eff6a70acd54017e576e4741e4896c0a7a63a54f7"
        )
    assert d["replays"] == 64 and d["reverse"] == bool(i)
    assert len(d["blocks"]) == 8
    assert [b[:2] for b in d["blocks"]] == [[96, 4096], [192, 6144]] * 4
    assert [(r["group"], r["arm"]) for r in d["rows"]] == list(probe.order(bool(i)))
    assert all(0 < r["us"] < float("inf") for r in d["rows"])
    assert d["summary"] == probe.summarize(d["rows"])


def test_report_only_allows_the_exact_archive(monkeypatch):
    doc = report.load(task.ROOT / "muon721.json")
    monkeypatch.setattr(task, "sources", lambda: {"different": "build"})
    with pytest.raises(AssertionError):
        report.audit(doc, "muon", 721)
    report.audit(doc, "muon", 721, archived=True)
    doc["sources"].popitem()
    with pytest.raises(AssertionError):
        report.audit(doc, "muon", 721, archived=True)
