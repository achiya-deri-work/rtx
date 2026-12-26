"""Validate D512 producer experiments and detect unbalanced timing replays."""

import json
from itertools import pairwise, product

import pytest

from benchmarks import report_projection_commit as report


def test_replay_sequence():
    from benchmarks.probe_projection_history import sequence

    for seed, rev in product(range(1500, 1532), (False, True)):
        cycle = sequence(seed, rev)
        assert len(cycle) == 16
        assert set(pairwise(cycle + cycle[:1])) == set(product(report.KEYS, repeat=2))


def test_grids():
    from benchmarks import probe_projection_commit as barrier
    from benchmarks import probe_projection_vectors as vectors

    assert barrier.STAGE_BYTES == 18432
    for study, size in ((barrier, 32), (vectors, 25)):
        plans = list(study.plans())
        assert len(plans) == len(set(plans)) == size
        assert plans[0] == study.BASE


def test_archive(tmp_path):
    report.rebuild(report.ROOT, tmp_path)
    for stem in ("mixed", "fixed", "code", "paired", "screens"):
        csv = stem + ".csv"
        assert (report.ROOT / csv).read_bytes() == (tmp_path / csv).read_bytes()


def test_combined_is_identical():
    data = json.loads((report.ROOT / "resources.json").read_bytes())
    assert len(list(report.code_rows(data))) == 32
    data["1_1_2_2_2"]["machine_sha256"] = "changed"
    with pytest.raises(AssertionError):
        list(report.code_rows(data))


@pytest.mark.parametrize("field", ["mixed", "fixed"])
def test_drop_replay(field):
    data = json.loads((report.ROOT / "history0.json").read_bytes())
    row = data["rows"][0][field]
    if field == "fixed":
        row = row["dw_first"]
    row.pop()
    with pytest.raises(AssertionError):
        report.histories(0, data)
