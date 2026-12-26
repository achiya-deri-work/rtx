import pytest

from benchmarks import report_situ_muon_rms as audit


@pytest.mark.parametrize(
    "field", ["rates", "relative", "seed", "rows", "reference", "source"]
)
def test_reject_corruption(field):
    a = audit.load(audit.ROOT / "8192/selected.json")
    if field == "rates":
        a["rates"][1] *= 1.01
    elif field == "relative":
        a["rows"][0][3][0][-1] *= 2
    elif field == "rows":
        a["rows"][0] = a["rows"][1]
    else:
        a[field] = None
    with pytest.raises(AssertionError):
        audit.check(a, 8192)


def test_regenerate(tmp_path):
    for t in ("4096", "8192"):
        (tmp_path / t).symlink_to((audit.ROOT / t).resolve(), target_is_directory=True)
    for trial in audit.ROOT.glob("spectrum*.json.gz"):
        (tmp_path / trial.name).symlink_to(trial.resolve())
    rows = audit.report(tmp_path)
    assert (tmp_path / "spectrum.csv").read_bytes() == (
        audit.ROOT / "spectrum.csv"
    ).read_bytes()
    assert len(rows) == 60 and all(r["count"] == 192 for r in rows)
    assert (tmp_path / "summary.csv").read_bytes() == (
        audit.ROOT / "summary.csv"
    ).read_bytes()
