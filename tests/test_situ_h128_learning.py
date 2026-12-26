"""Evidence checks for the full H128 paired training study."""

from statistics import mean

import pytest

from benchmarks.report_situ_h128_learning import ROOT, audit, load, match, run, save


def test_archive(tmp_path):
    tables = run(ROOT)
    assert len(tables["runtime"]) == 24
    assert len(tables["points"]) == 12 * 35
    assert len(tables["summary"]) == 40
    assert len(tables["sensitivity"]) == 40
    for row in tables["summary"]:
        if row["window"] == "late" and row["view"] == "native":
            cuts = [
                p
                for p in tables["sensitivity"]
                if all(p[k] == row[k] for k in ("experts", "opt", "basis"))
            ]
            assert [p["omitted_mx_step"] for p in cuts] == list(range(2600, 3100, 100))
            for key in ("loss_delta", "accuracy_delta"):
                assert mean(p[key] for p in cuts) == pytest.approx(row[key])
    assert sum(r["within_margins"] != "" for r in tables["summary"]) == 4
    save(tmp_path, tables)
    for name in [*(f"{k}.csv" for k in tables), "curves.js"]:
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.parametrize(
    "field", ["init", "validation", "zero", "data", "device", "budget"]
)
def test_mismatch(field):
    mx, nv = [load(ROOT / "e128_muon" / f"{arm}711.json") for arm in ("mx", "publish")]
    if field == "budget":
        nv["budget"][-1]["ms"] *= 1.01
    else:
        nv[field] = None
    with pytest.raises(AssertionError):
        match(mx, nv)


@pytest.mark.parametrize(
    "bad", ["prefix", "endpoint", "intervals", "finite", "milestone"]
)
def test_invalid_trajectory(bad):
    nv = load(ROOT / "e64_adamw" / "publish711.json")
    if bad == "prefix":
        nv["history"][523][1] = 0.0
    elif bad == "endpoint":
        nv["fixed"].pop()
    elif bad == "intervals":
        nv["intervals"][0][1] += 100
    elif bad == "finite":
        nv["history"][800][0] = float("nan")
    else:
        nv["budget"][1]["refstep"] = 2600
    with pytest.raises(AssertionError):
        audit(nv, 64, "adamw", 711, "publish")
