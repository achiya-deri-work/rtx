"""Require coverage of every gate, up and down on matched optimizer trajectories."""

import gzip
import json

import pytest

from benchmarks import report_situ_wide_steps as audit


def test_regenerate_step_sizes(tmp_path):
    for f in (*audit.ROOT.glob("probe_*.json.gz"), audit.ROOT / "muon721.json"):
        (tmp_path / f.name).symlink_to(f.resolve())
    rows = audit.report(tmp_path)
    assert len(rows) == 400
    assert (tmp_path / "steps.csv").read_bytes() == (
        audit.ROOT / "steps.csv"
    ).read_bytes()
    for r in rows:
        if r["matrix"] == "all" and r["layer"] == "all":
            assert r["count"] == 1536


@pytest.mark.parametrize("field", ["missing", "duplicate", "rms", "history", "source"])
def test_reject_bad_probe(field):
    ref = audit.task.control.study.load(audit.ROOT / "muon721.json")
    with gzip.open(audit.ROOT / "probe_rms_packed.json.gz") as f:
        d = json.load(f)
    if field == "missing":
        d["probes"][-1][-1].pop()
    elif field == "duplicate":
        d["probes"][-1] = d["probes"][0]
    elif field == "rms":
        d["probes"][0][3][0][1] *= 0.9
    elif field == "source":
        d["script"] = "bad"
    else:
        d["history"][500][0] += 0.1
    with pytest.raises(AssertionError):
        audit.check(d, ref, "rms", "packed")
