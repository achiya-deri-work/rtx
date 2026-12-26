"""Offline checks for the tuned bidirectional encoder qualification."""

import json

import pytest

from benchmarks.report_dense_eden_stack import (
    ROOT,
    check_retention,
    reference_dir,
    review,
)


def read(opt, width=512):
    folder = ROOT / ("stack" if width == 512 else "stack1024")
    data = json.loads((folder / f"{opt}.json").read_bytes())
    ref = (reference_dir(width, opt) / f"{opt}741.json").read_bytes()
    return data, ref


@pytest.mark.parametrize("opt", ["adamw", "muon"])
@pytest.mark.parametrize("width", [512, 1024])
def test_dense_eden_integration(opt, width):
    data, ref = read(opt, width)
    assert data["train"]["opt"] == opt
    assert data["train"]["recipe"]["width"] == width
    central, floor = review(**data, reference=ref)
    assert central >= floor >= 1.25


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("train", "history", "B", 749, 0), 0.0),
        (("train", "rows", 0, "native", 1), 0.0),
        (("train", "ratios", "gpu_ms", 2), 2.0),
        (("trials", "out", 0, "status"), "runtime_error"),
        (("restart", "tuning", 16, "trials"), 1),
        (("restart", "marks", 1, "state", "digest"), "bad"),
        (("restart", "marks", 0, "rng", "digest"), "bad"),
        (("restart", "marks", 1, "history", 1, 0), 0.0),
        (("restart", "inference", "plans", 15, "plan"), {}),
        (("restart", "inference", "graph"), False),
        (("restart", "inference", "reuse"), False),
    ],
)
def test_reject_mismatched_evidence(path, value):
    data, ref = read("muon")
    record = data
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = value
    with pytest.raises(AssertionError):
        review(**data, reference=ref)


@pytest.mark.parametrize("invalid", ["cost", "joint", "parallel", "retune"])
def test_preparation_must_repay_forward_cost(invalid):
    data, _ = read("muon", 1024)
    item = data["restart"]["tuning"][1]
    phases = item["phases"]
    assert item["key"] == "out" and item["plan"]["prepack"]
    if invalid == "cost":
        phases["matched"]["backward"] = phases["columns"]["backward"]
    elif invalid == "joint":
        phases["matched"]["joint"] = phases["columns"]["joint"]
    elif invalid == "parallel":
        phases["matched"]["plan"]["parallel"] = "serial"
    else:
        phases["qualification_trials"] = 1
    with pytest.raises(AssertionError):
        check_retention(item)


def test_stack_weight_conversion():
    from benchmarks.snapshot_masked_dense import stack_state

    record = {"recipe": {"depth": 1}, "steps": 1, "history": {"B": [1.0]}}
    params = {
        "layers.0.mlp.gate_up_weight": 7,
        "layers.0.mlp.down_weight": 9,
        "other": 3,
    }
    state = {"cursor": 1, "history": [1.0], "model": params}
    res = stack_state(state, record)
    assert res == {
        "layers.0.mlp.gate_up_proj.weight": 7,
        "layers.0.mlp.down_proj.weight": 9,
        "other": 3,
    }
    assert "layers.0.mlp.gate_up_weight" in params
    with pytest.raises(ValueError, match="trajectory"):
        stack_state(dict(state, cursor=2), record)
    params["layers.0.mlp.down_proj.weight"] = 9
    with pytest.raises(ValueError, match="Ambiguous"):
        stack_state(state, record)


def test_packed_muon_rebuild(tmp_path):
    from benchmarks.report_dense_inference import report

    folder = ROOT / "muon_prefill"
    for name in ("d512", "d1024"):
        (tmp_path / name).symlink_to((folder / name).resolve())
    report(ROOT, stack=tmp_path)
    assert (tmp_path / "inference.csv").read_bytes() == (
        folder / "inference.csv"
    ).read_bytes()


def test_saved_projection_rebuild(tmp_path):
    from benchmarks.report_dense_eden_saves import FOLDER, run

    for opt in ("adamw", "muon"):
        name = f"{opt}.saves.json"
        (tmp_path / name).symlink_to((FOLDER / name).resolve())
    run(tmp_path)
    assert (tmp_path / "saves.csv").read_bytes() == (FOLDER / "saves.csv").read_bytes()


@pytest.mark.parametrize("invalid", ["source", "plan", "order", "history"])
def test_saved_projection_controls(invalid):
    from benchmarks.report_dense_eden_saves import FOLDER, validate

    doc = json.loads((FOLDER / "adamw.saves.json").read_bytes())
    if invalid == "source":
        doc["source"] = "bad"
    elif invalid == "plan":
        doc["schedules"]["both"]["out"]["prepack"] = False
    elif invalid == "order":
        doc["rows"][0], doc["rows"][1] = doc["rows"][1], doc["rows"][0]
    else:
        doc["history"]["qkv"][15][0] += 1
    with pytest.raises(AssertionError):
        validate(doc, "adamw")


def test_projection_refinement_uses_fresh_timings():
    from benchmarks.report_dense_eden_saves import FOLDER, ORDERS

    doc = json.loads((FOLDER / "retry.json").read_bytes())
    rows = doc["rows"]
    assert "".join(r["arm"] for r in rows) == "".join(ORDERS)
    history = (FOLDER / "retry/observations.jsonl").read_text().splitlines()
    missed = json.loads(history[30])
    assert not missed["outcome"]["metadata"]["sampling"]["collection"]["stationary"]
    for r in rows:
        assert r["trials"] == len(r["raw"]) == 2
        (candidate,) = (x for x in r["raw"] if x["config"]["prepack"])
        assert (candidate["config_id"] == missed["config_id"]) == (r["arm"] == "B")
        if r["config"]["prepack"]:
            assert candidate["outcome"]["metadata"]["sampling"]["collection"][
                "stationary"
            ]
            assert (
                r["evidence"]["columns"]["backward"]
                == candidate["outcome"]["median_ms"]
            )
        check_retention({"plan": r["config"], "phases": r["evidence"]}, reload=False)
    assert [
        sum(r["config"]["prepack"] for r in rows if r["arm"] == k) for k in "AB"
    ] == [0, 5]
