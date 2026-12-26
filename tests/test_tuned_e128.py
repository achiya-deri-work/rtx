"""Validate the E128 fused search evidence and both training trajectories."""

from dataclasses import replace

import pytest

from benchmarks.report_tuned_e128 import (
    FOLDER,
    OPTS,
    check_resume,
    read,
    report,
    verify_run,
    verify_search,
)
from rtx.autotune.situ_prepared import PreparedWorkload


@pytest.mark.parametrize("opt", OPTS)
def test_publication_workload(opt):
    task = PreparedWorkload(32768, 768, 128, opt, 8)
    assert task.candidates() == replace(task, depth=4).candidates()
    assert {p.publication for p in task.candidates()} == {"grouped", "per_bank"}
    for k, v in (
        ("width", 512),
        ("depth", 7),
        ("optimizer", "other"),
        ("tokens", 8192),
        ("experts", 64),
        ("top_k", 2),
        ("hidden", 256),
    ):
        with pytest.raises(ValueError):
            replace(task, **{k: v}).candidates()


def test_tuned_tables(tmp_path):
    for path in FOLDER.glob("*.json"):
        (tmp_path / path.name).symlink_to(path.resolve())
    report(tmp_path)
    for name in ("seeds.csv", "updates.csv", "trials.csv"):
        assert (tmp_path / name).read_bytes() == (FOLDER / name).read_bytes()


@pytest.mark.parametrize(
    "error",
    [
        "timing",
        "drift",
        "writer",
        "binding",
        "rms",
        "replay",
        "checkpoint",
        "rng",
        "gradient",
        "mask",
        "time",
        "common",
        "overflow",
    ],
)
def test_reject_bad_search_or_training(error):
    opt = "adamw"
    doc = read(FOLDER / f"{opt}.search.json")
    pair = read(FOLDER / f"{opt}742.json")
    if error == "timing":
        doc["nv"]["out"]["phases"]["matched"]["backward"] = 0
    elif error == "drift":
        for trial in doc["trials"]["nv_qkv_f"]:
            if trial["plan"] == doc["nv"]["qkv_f"]["plan"]:
                trial["eligible"] = False
    elif error == "writer":
        doc["publication"]["selection"]["plan"]["publication"] = "per_bank"
    elif error == "binding":
        pair["stack"]["bindings"]["mx"].pop()
    elif error == "rms":
        pair["recipe"]["qk_norm"] = "none"
    elif error == "replay":
        doc["resume"]["selection"]["trials"] = 1
    elif error == "checkpoint":
        doc["resume"]["snapshots"][0]["layouts"]["digest"] = "bad"
    elif error == "rng":
        for phase in ("save", "resume"):
            doc[phase]["snapshots"][1]["rng"]["digest"] = "00" * 32
    elif error == "gradient":
        pair["history"]["B"][123][2] *= 2
    elif error == "mask":
        pair["task"]["mask_seed"] += 1
    elif error == "time":
        pair["rows"][0]["wall_ms"] += 10
    elif error == "common":
        next(r for r in pair["rows"] if "common" in r)["common"][0] = 1
    else:
        pair["repairs"].append([105, 3])
    with pytest.raises(AssertionError):
        list(verify_search(doc, opt))
        check_resume(doc)
        verify_run(pair, doc, opt, 742)


def test_prepared_columns_rebuild(tmp_path):
    from benchmarks.report_e128_prepared_output import report as rebuild

    for opt in OPTS:
        for suffix in ("output", "search"):
            name = f"{opt}.{suffix}.json"
            (tmp_path / name).symlink_to((FOLDER / name).resolve())
    rebuild(tmp_path)
    assert (tmp_path / "output.csv").read_bytes() == (
        FOLDER / "output.csv"
    ).read_bytes()


@pytest.mark.parametrize(
    "bad", ["order", "independent", "derivative", "rounding", "timing", "phase"]
)
def test_preparation_control(bad):
    from benchmarks.report_e128_prepared_output import summary

    out = read(FOLDER / "muon.output.json")
    doc = read(FOLDER / "muon.search.json")
    if bad == "order":
        out["rows"][0], out["rows"][1] = out["rows"][1], out["rows"][0]
    elif bad == "independent":
        out["modes"]["bf16"]["plan"]["dx"] = "k256"
    elif bad == "derivative":
        out["history"]["seeded"][54][2] = 0
    elif bad == "rounding":
        out["modes"]["seeded"]["extra"]["bytes"] = 1
    elif bad == "phase":
        out["rows"][3]["phase_ms"][1] = -0.1
    else:
        out["pairs"]["columns_to_seeded"]["speed"] *= 2
    with pytest.raises(AssertionError):
        summary(out, doc, "muon")
