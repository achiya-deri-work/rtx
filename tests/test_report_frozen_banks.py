"""Ensure fixed and tuned controls cannot disappear from the paired E32 report."""

import json
from copy import deepcopy

import pytest

from benchmarks.report_frozen_banks import paired, study, timings


@pytest.mark.parametrize("shard", [0, 1])
def test_frozen_pairs(shard):
    # Exercise the audit using real archived measurements solely as fixtures.
    prior = json.loads((study.t.DEST / f"prefill{shard}.json").read_text())
    rows = []
    for row in prior["timings"]:
        if row["other"] == "hybrid":
            for name in ("fixed", "separate"):
                r = deepcopy(row)
                r["other"] = name
                for sample in r["samples"]:
                    if sample["arm"] == "hybrid":
                        sample["arm"] = name
                rows.append(r)
        else:
            rows.append(row)
    prior["timings"] = rows
    prior["paired"] = [paired(r, bool(shard)) for r in rows]
    assert len(timings(prior, shard)) == 12
    with pytest.raises(ValueError, match="order"):
        timings(prior, 1 - shard)
    prior["paired"][0]["min"] += 1
    with pytest.raises(ValueError, match="statistics"):
        timings(prior, shard)
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match="Incomplete"):
        timings(prior, shard)


@pytest.mark.parametrize("shard", [0, 1])
def test_archived_trials(shard):
    from benchmarks.report_frozen_banks import shared_trials

    root = study.t.DEST / "banks" / f"run{shard}"
    if not (root / "timing.json").exists():
        pytest.skip("Requires completed prefill measurements")
    prior = json.loads((study.t.DEST / f"prefill{shard}.json").read_text())
    rec = json.loads((root / "timing.json").read_text())
    journal = (root / "observations.jsonl").read_bytes()
    rows = shared_trials(journal, rec, prior)
    assert len(rows) == 24
    assert sum(r["selected"] for r in rows) == 3
    with pytest.raises(ValueError, match="trials"):
        shared_trials(journal + b"\n", rec, prior)
    rec["modes"]["separate"]["plans"][2]["shared"]["128"] = {}
    with pytest.raises(ValueError, match="plans"):
        shared_trials(journal, rec, prior)


def test_compiler_observations():
    from benchmarks.report_frozen_banks import startup_reuse

    root = study.t.DEST / "banks" / "run0"
    record = json.loads((root / "start.json").read_text())
    setup = json.loads((root / "setup.json").read_text())
    rows = startup_reuse(record, setup, 0)
    assert len(rows) == 12
    assert [row["count"] for row in rows] == [18] * 3 + [3] * 6 + [18] * 3
    record["samples"][6]["calls"].pop()
    with pytest.raises(ValueError, match="compiler"):
        startup_reuse(record, setup, 0)


def test_historical_measurement_requires_exact_bytes(tmp_path):
    from benchmarks.report_trained_moe_prefill import measurement

    p = tmp_path / "record.json"
    for key, source in (
        ("prefill", study.t.DEST / "prefill0.json"),
        ("banks", study.t.DEST / "banks" / "run0" / "timing.json"),
    ):
        raw = source.read_bytes()
        p.write_bytes(raw)
        assert measurement(p, key, 0, "other") == json.loads(raw)
        p.write_bytes(raw + b"\n")
        with pytest.raises(ValueError, match="archive"):
            measurement(p, key, 0, "other")
