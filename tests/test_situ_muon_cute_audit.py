"""Check equality and timing records for the CuTe RMS study."""

import pytest

from benchmarks import report_situ_muon_cute as audit


def test_rebuild_cute_report(tmp_path):
    for f in ("4096", "8192", "timing4096.json.gz", "timing8192.json.gz"):
        (tmp_path / f).symlink_to((audit.ROOT / f).resolve())
    rows = audit.report(tmp_path)
    assert len(rows) == 2 * len(audit.bench.PAIRS) * 4
    assert (tmp_path / "timings.csv").read_bytes() == (
        audit.ROOT / "timings.csv"
    ).read_bytes()


@pytest.mark.parametrize(
    "field",
    ("plan", "hash", "phase", "missing", "negative", "arms", "order", "gap", "driver"),
)
def test_cute_timing_rejects_bad_record(field):
    meta = audit.load(audit.ROOT / "4096/setup.json")
    data = audit.load(audit.ROOT / "timing4096.json")
    pair = data["pairs"][0]
    if field == "plan":
        data["plans"][0] = "unmeasured"
    elif field == "hash":
        data["validated"]["nv_cute"] = data["validated"]["nv_shape"]
    elif field == "phase":
        pair["phase_ms"][1][1][1] += 1
    elif field == "missing":
        data["pairs"].pop()
    elif field == "negative":
        pair["phase_ms"][0][1][1] = -1
    elif field == "arms":
        pair["metadata"]["arms"]["B"] = "nv_shape"
    elif field == "order":
        pair["phase_ms"][0][0] = "B"
    elif field == "gap":
        pair["gap_s"] = 0
    else:
        data["driver"] = "wrong"
    with pytest.raises((AssertionError, ValueError)):
        list(audit.timings(data, meta))
