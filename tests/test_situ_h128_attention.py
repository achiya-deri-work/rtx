"""Audit attention comparisons and the V strides used for first-hit tuning."""

import pytest

from benchmarks.report_situ_h128_attention import BASE, ROOT, load, report, save, verify


def test_archive(tmp_path):
    results = report()
    assert len(results["times"]) == 20 and len(results["ratios"]) == 10
    assert len(results["preparation"]) == 2
    save(tmp_path, results)
    for name in results:
        assert (ROOT / f"{name}.csv").read_bytes() == (
            tmp_path / f"{name}.csv"
        ).read_bytes()


@pytest.mark.parametrize(
    "field",
    ["stride", "precision", "plan", "tuning", "profile", "validation", "groups"],
)
def test_reject(field):
    run = load(ROOT / "hat128mx.json")
    winner = load(ROOT / "plan128.json")
    if field == "stride":
        run["plan"][0][5][0] //= 3
    elif field == "precision":
        run["deterministic"] = True
    elif field == "plan":
        run["plan"][1][0] += 1
    elif field == "tuning":
        winner["metadata"]["trials"].popitem()
    elif field == "profile":
        winner["config"]["profile"][0][0][0] -= 1
    elif field == "validation":
        run["validation"] = "changed"
    else:
        run["groups"][2]["publish"].pop()
    with pytest.raises(AssertionError):
        verify(run, load(BASE / "hpool128x32panel.json"), "mx", winner)


@pytest.mark.parametrize("field", ["exact", "orders", "time"])
def test_reject_unpaired_probe(field):
    from benchmarks.report_situ_h128_attention import preparation

    probe = load(ROOT / "prep64.json")
    if field == "exact":
        probe[field] = False
    elif field == "orders":
        probe[field][1] = probe[field][0]
    else:
        probe["groups_us"][0][3] = float("nan")
    with pytest.raises(AssertionError):
        preparation(probe, load(BASE / "hpool64x32panel.json"))
