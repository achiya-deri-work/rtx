"""Audit the eight-block study, including the actual time-budget continuation."""

import pytest

from benchmarks.report_deep_e128 import ROOT, SEEDS, read, report, verify

STUDY = ROOT / "depth8"


def test_tables(tmp_path):
    for path in STUDY.glob("*.json"):
        (tmp_path / path.name).symlink_to(path.resolve())
    report(tmp_path, SEEDS, isolated=True)
    for name in ("curves.csv", "isolated.csv", "updates.csv", "seeds.csv"):
        assert (tmp_path / name).read_bytes() == (STUDY / name).read_bytes()


@pytest.mark.parametrize(
    "field",
    (
        "mask",
        "recipe",
        "depth",
        "paired_ms",
        "extra_steps",
        "overlap",
        "repair",
        "bad_score",
        "nonfinite_tail",
        "history",
        "speed",
        "duration",
        "early_stop",
    ),
)
def test_reject_changed_protocol(field):
    d = read(STUDY / "adamw741.json")
    if field == "mask":
        d["task"]["mask_seed"] += 1
    elif field == "recipe":
        d["recipe"]["price"]["steps"] = 3
    elif field == "depth":
        d["params"] -= 1
    elif field == "paired_ms":
        d["paired_ms"]["A"] *= 1.1
    elif field == "extra_steps":
        d["tail"][0]["count"] += 1
    elif field == "overlap":
        d["extra"]["start"] = 0
    elif field == "repair":
        d["repairs"].append([913, 5])
    elif field == "bad_score":
        d["equal_clock"]["nv_as_mx"][1] = 1.1
    elif field == "nonfinite_tail":
        d["history"]["B"][-1][2] = float("nan")
    elif field == "history":
        d["history"]["B"].pop()
    elif field == "speed":
        d["ratios"]["wall_ms"][0] *= 1.1
    elif field == "duration":
        d["nv_total_ms"] -= 100
    elif field == "early_stop":
        r = d["tail"].pop()
        d["nv_total_ms"] -= r["wall_ms"]
        d["clock_fraction"] = d["nv_total_ms"] / d["paired_ms"]["A"]
        d["equal_clock"]["step"] -= r["count"]
        del d["history"]["B"][-r["count"] :]
    with pytest.raises(AssertionError):
        verify(d, "adamw", 741, read(ROOT / "adamw741.json"))


@pytest.mark.parametrize("opt,slots", [("adamw", 491), ("muon", 411)])
@pytest.mark.parametrize("implementation", ["benchmark", "layer"])
def test_fresh_process_restart(opt, slots, implementation):
    from hashlib import sha256

    path = STUDY / f"{opt}742.json"
    ref = read(path)
    evidence = read(STUDY / "restart" / path.name)
    if implementation == "layer":
        archived = evidence["runs"][0]
        evidence = read(STUDY / "restart" / "layer" / path.name)
        assert evidence["restored_router"] == "layer"
        assert {"experimental_e128.py", "experimental_parallel_qb.py"} <= evidence[
            "sources"
        ].keys()
        assert evidence["runs"][1]["snapshots"] == archived["snapshots"]
    original, restored = evidence["runs"]
    assert evidence["forced_repairs"] == 16 and original["pid"] != restored["pid"]
    assert restored == {**original, "pid": restored["pid"]}
    assert len(bytes.fromhex(original["checkpoint"])) == 32
    meta = original["meta"]
    assert meta["archive"] == sha256(path.read_bytes()).hexdigest()
    for k in ("recipe", "opt", "seed", "data", "validation", "device"):
        assert meta[k] == ref[k]
    a, b = original["snapshots"]
    for step, snapshot in ((105, a), (198, b)):
        assert step == snapshot["step"]
        assert snapshot["score"] == next(
            row["native"]
            for row in ref["rows"]
            if row["arm"] == "B" and row["step"] == step
        )
        assert original["size"] > snapshot["state"]["bytes"] > 2_000_000_000
        for k, n in (("state", slots), ("rng", 2), ("parameters", 98), ("layouts", 64)):
            assert snapshot[k]["tensors"] == n
            assert len(bytes.fromhex(snapshot[k]["digest"])) == 32
            assert a[k]["digest"] != b[k]["digest"]
