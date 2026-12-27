"""CPU checks for the published layer benchmarks."""

import gzip
import json
from pathlib import Path

import pytest

from benchmarks.readme_bench import ATTENTION, CASES, summarize
from benchmarks.readme_results import ORDERS, PHASES, details, table

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/readme_bench"


def test_paired_estimator_uses_median_of_within_group_ratios():
    # Candidate/control ratios 0.1, 0.2, 0.8 and 1.0 have a median of 0.5.
    groups = []
    for order, ratio in zip(ORDERS, (0.1, 0.2, 0.8, 1), strict=True):
        groups.append(
            {
                "order": order,
                "A": [dict.fromkeys(PHASES, 1)] * 4,
                "B": [dict.fromkeys(PHASES, ratio)] * 4,
            }
        )
    assert summarize(groups)["joint"]["speedup"] == pytest.approx(2)


def test_published_results_match_samples_and_readme():
    rows = json.loads((STUDY / "measurements.json").read_text())
    dynamic = json.loads((STUDY / "dynamic.json").read_text())
    tuning = json.loads(gzip.decompress((STUDY / "tuning.json.gz").read_bytes()))
    expected = {(case, fmt) for case in CASES for fmt in ("mxfp8", "nvfp4")}
    expected |= {(case, "mxfp8") for case in ATTENTION}
    for subset, cases in (
        (rows, expected),
        (dynamic, {k for k in expected if CASES.get(k[0], [""])[0] == "linear"}),
    ):
        assert len(subset) == len(cases)
        assert {(r["case"], r["fmt"]) for r in subset} == cases
        for row in subset:
            assert tuple(row["shape"]) == {**CASES, **ATTENTION}[row["case"]]
            groups = row["groups_ms"]
            assert tuple(g["order"] for g in groups) == ORDERS
            assert all(len(g["A"]) == len(g["B"]) == 4 for g in groups)
            for key, values in summarize(groups).items():
                assert row["summary"][key]["speedup"] == pytest.approx(values["speedup"])
                assert row["summary"][key]["median_ms"] == pytest.approx(values["median_ms"])
                assert row["summary"][key]["groups"] == pytest.approx(values["groups"])
            for arm in ("control", "candidate"):
                assert max(row[arm]["replay_relative_l2"]) <= 0.01
    moe = json.loads(gzip.decompress((STUDY / "moe_panels.json.gz").read_bytes()))
    revised = [r for r in rows if r["shape"][0] != "moe"] + moe["layers"]
    assert table(revised, dynamic) in (ROOT / "README.md").read_text()
    assert details(rows, tuning, dynamic) == (STUDY / "results.md").read_text()


def test_moe_panel_requalification():
    study = json.loads(gzip.decompress((STUDY / "moe_panels.json.gz").read_bytes()))
    tuning = json.loads(gzip.decompress((STUDY / "moe_tuning.json.gz").read_bytes()))
    report = (STUDY / "moe_panels.md").read_text()
    cases = {k for k, shape in CASES.items() if shape[0] == "moe"}
    for key, mode in (("layers", "outer_capture"), ("direct", "selected_direct")):
        rows = study[key]
        assert len(rows) == 2 * len(cases)
        assert {(r["case"], r["fmt"]) for r in rows} == {
            (case, fmt) for case in cases for fmt in ("mxfp8", "nvfp4")
        }
        for row in rows:
            assert tuple(row["shape"]) == CASES[row["case"]]
            assert row["plans"]["shared_measurement_mode"] == mode
            assert tuple(g["order"] for g in row["groups_ms"]) == ORDERS
            assert all(len(g["A"]) == len(g["B"]) == 4 for g in row["groups_ms"])
            assert summarize(row["groups_ms"]) == row["summary"]
            if key == "layers":
                ratios = " | ".join(f"{row['summary'][p]['speedup']:.3f}×" for p in PHASES)
                assert f"| {row['case'].upper()} | {row['fmt'].upper()} | {ratios} |" in report
            for arm in ("control", "candidate"):
                assert max(row[arm]["replay_relative_l2"]) <= 0.01
    winners = {
        r["problem"]["m"]: r
        for r in tuning
        if r["family"] == "mxfp8_balanced_experts" and r.get("phase") == "train"
    }
    assert set(study["routed"]) == cases
    for case, row in study["routed"].items():
        _, tokens, _, _, experts, k, _ = CASES[case]
        winner = winners[tokens]
        assert winner["attempts"] == 32
        assert winner["statuses"] == {"ok": 32}
        config = winner["config"]
        assert config["training_state"] == "saved_product" and config["save_expert_output"]
        slots, group = config["backward_panels"]
        assert group == experts and (tokens * k) % (experts * slots) == 0
        assert tuple(g["order"] for g in row["groups_ms"]) == ORDERS
        speeds = summarize(row["groups_ms"])
        ratios = " | ".join(f"{speeds[p]['speedup']:.3f}×" for p in PHASES[:3])
        assert f"| {case.upper()} | {ratios} |" in report
        assert max(row["relative_l2"]) < 1e-6
        for arm in "AB":
            mem = row["allocated_bytes"][arm]
            assert 0 < mem["forward_live"] <= mem["training_peak"]


def test_routes_compare_logical_assignments():
    import torch

    from benchmarks.readme_bench import check_routes

    ids = torch.tensor([[0, 1], [1, 0]])
    weights = torch.tensor([[0.2, 0.7], [0.3, 0.8]])
    inverse = torch.tensor([[0, 3], [1, 2]])
    route = (ids, weights, inverse)
    reordered = (ids.flip(1), weights.flip(1), torch.tensor([[2, 1], [3, 0]]))
    check_routes(route, reordered)
    with pytest.raises(AssertionError):
        check_routes(route, (ids, weights.flip(1), inverse))
    with pytest.raises(ValueError, match="assignments"):
        check_routes((ids, weights, inverse[:, :1]), (ids, weights, inverse[:, 1:]))


def test_skip_only_matching_moe_timing_modes(tmp_path):
    from types import SimpleNamespace

    from benchmarks.readme_bench import run

    opts = SimpleNamespace(out=tmp_path, dynamic=False, shared_mode="outer_capture")
    (tmp_path / "e32-mxfp8.json").write_text('{"plans": {}}')
    with pytest.raises(ValueError, match="selected_direct"):
        run("e32", "mxfp8", opts)
    opts.shared_mode = "selected_direct"
    run("e32", "mxfp8", opts)


def test_prepared_linear_followup():
    import statistics

    from rtx._inference_linear import _choice

    rows = json.loads((STUDY / "prepacked.json").read_text())
    expected = {
        (name, case[1], fmt)
        for name, case in CASES.items()
        if case[0] == "linear"
        for fmt in ("mxfp8", "nvfp4")
    }
    expected.update(("qkv", t, fmt) for t in (1024, 2048, 4096) for fmt in ("mxfp8", "nvfp4"))
    assert len(rows) == len(expected)
    assert sum(row["selected"]["packed"] for row in rows) == 9
    for row in rows:
        meta = row["metadata"]
        expected.remove((meta["case"], meta["tokens"], meta["fmt"]))
        selected = row["selected"]
        choice = _choice(tuple(selected["groups"]), selected["trials"])
        assert selected["packed"] == choice.packed
        assert selected["speedup"] == pytest.approx(choice.speedup)
        assert tuple(g["order"] for g in row["groups"]) == ORDERS
        ratios = [statistics.median(g["B"]) / statistics.median(g["A"]) for g in row["groups"]]
        assert row["summary"]["speedup_a_over_b"] == pytest.approx(1 / statistics.median(ratios))
        if choice.packed:
            assert max(ratios) <= 1 / 1.05


def test_profiled_moe_followup():
    data = json.loads((STUDY / "moe_profile.json").read_text())
    for case in ("e32", "e60", "e100"):
        for fmt in ("bf16", "mxfp8", "nvfp4"):
            spans = data["spans_us"][f"{case}_{fmt}"]
            assert len(spans) == 6
            if fmt == "bf16":
                continue
            for row in spans:
                assert row["bwd"] == pytest.approx(
                    row["shared_cast"] + row["routed"] + row["router_add"], abs=0.003
                )
                assert 0 < row["gemms"] < row["routed"]
    for fmt in ("mxfp8", "nvfp4"):
        ablation = data["e32_shared"][fmt]
        assert ablation["max_relative_l2"] == 0
        results = summarize(ablation["groups_ms"])
        assert min(results["joint"]["groups"]) > 1.08
