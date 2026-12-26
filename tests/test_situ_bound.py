"""Regression checks for E32 live graph evidence."""

from types import SimpleNamespace

import pytest

from benchmarks import plot_situ_bound as dashboard
from benchmarks import report_situ_bound as evidence

study = evidence.study


def test_mx_master_selection():
    masters = [object(), object()]
    assert study.weights(SimpleNamespace(masters=masters, banks=())) is masters
    nv = study.base.Update.__new__(study.base.Update)
    nv.banks = [SimpleNamespace(master=p) for p in masters]
    assert study.weights(nv) == masters


@pytest.mark.parametrize("field", ["winner", "cached", "samples"])
def test_schedule_integrity(field):
    meta = evidence.load(evidence.ROOT / "4096" / "setup.json")
    row = meta["setup"][0]
    if field == "samples":
        del row[field][row["winner"]]
    else:
        row[field] = "invalid"
    with pytest.raises(AssertionError):
        evidence.validate_setup(meta, 4096)


@pytest.mark.parametrize(
    "field", ["state", "grads", "rng", "routes", "native", "common", "history", "init"]
)
def test_reject_any_schedule_drift(field):
    run = evidence.load(evidence.ROOT / "8192" / "731.json")
    ref = run["reference"]
    if field == "history":
        ref[field][52][-1] += 1e-7
    elif field == "init":
        ref[field] = "13" * 32
    elif field in ("native", "common"):
        ref["records"][2][field][0] += 1e-7
    else:
        ref["records"][2][field] = "12" * 32
    with pytest.raises(AssertionError):
        evidence.audit(run, 8192, 731, False)


def test_regenerate(tmp_path):
    for pool in evidence.POOLS:
        (tmp_path / str(pool)).symlink_to(
            (evidence.ROOT / str(pool)).resolve(), target_is_directory=True
        )
    rows = evidence.report(tmp_path, False)
    assert len(rows) == 8
    for name in ("scores.csv", "selections.csv", "summary.csv"):
        assert (tmp_path / name).read_bytes() == (evidence.ROOT / name).read_bytes()

    assert dashboard.render(tmp_path) == (evidence.ROOT / "index.html").read_text()


def test_reject_nonfinite_common_control():
    run = evidence.load(evidence.ROOT / "8192" / "731.json")
    run["mx"]["records"][3]["common"][0] = float("nan")
    with pytest.raises(AssertionError):
        evidence.audit(run, 8192, 731, False)
