"""Check the matched E128 optimizer comparison and dashboard inputs."""

import pytest

from benchmarks import report_situ_wide_rms as audit


def first():
    name = "muon721.json"
    return audit.load(audit.ROOT / name), audit.load(audit.parent.ROOT / name)


@pytest.mark.parametrize(
    "field",
    (
        "step",
        "seed",
        "inactive",
        "sources",
        "wrong_precision",
        "repair",
        "history",
        "nan",
        "init",
    ),
)
def test_training_audit(field):
    d, old = first()
    if field == "step":
        d["records"][-1]["step"] -= 1
    elif field == "seed":
        d["seed"] = 722
    elif field == "inactive":
        d["captures"]["nv_gu"] = 0
    elif field == "sources":
        d["sources"] = old["sources"]
    elif field == "wrong_precision":
        d["history"]["packed"], d["history"]["baseline"] = (
            d["history"]["baseline"],
            d["history"]["packed"],
        )
    elif field == "repair":
        d["repairs"].append([50, 2])
    elif field == "history":
        d["history"]["baseline"] = old["history"]["baseline"]
    elif field == "nan":
        d["records"][2]["baseline"]["scores"]["primary"]["native"][0] = float("nan")
    else:
        d["init"] = "0" * 64
    with pytest.raises(AssertionError):
        audit.check(d, old, 721)


@pytest.mark.parametrize(
    "field", ("count", "arm", "group", "time", "history", "eval", "source", "uuid")
)
def test_paired_audit(field):
    d, old = first()
    t = audit.load(audit.ROOT / "paired.json")
    if field == "count":
        t["rows"].pop()
    elif field == "arm":
        t["rows"][1]["key"] = t["rows"][0]["key"]
    elif field == "group":
        t["rows"][-1]["group"] = 0
    elif field == "time":
        t["rows"][6]["wall_ms"] = 0
    elif field == "history":
        t["history"]["nv_rms"][-1][0] += 0.001
    elif field == "eval":
        t["eval"]["mx_shape"][0] += 0.01
    elif field == "source":
        t["script"] = "drift"
    else:
        t["device"] = d["device"]
    with pytest.raises((AssertionError, ValueError)):
        audit.validate_clock(t, old, d)


def test_regenerate_e128_rms(tmp_path):
    from benchmarks import plot_situ_wide_rms as chart

    for f in audit.ROOT.glob("*.json"):
        (tmp_path / f.name).symlink_to(f.resolve())
    result = audit.report(tmp_path)
    chart.render(tmp_path)
    assert len(result["paired"]) == 20
    assert len(result["changes"]) == 32
    assert len(result["summary"]) == 24
    for name in [*(f"{key}.csv" for key in result), "index.html"]:
        assert (tmp_path / name).read_bytes() == (audit.ROOT / name).read_bytes()
    for r in result["changes"]:
        assert r["delta"] == pytest.approx(r["rms"] - r["shape"])
        assert r["delta"] == pytest.approx((r["s721"] + r["s722"] + r["s723"]) / 3)


def test_time_to_control_needs_both_metrics_and_persistence():
    d, old = first()
    target = old["records"][-1]["packed"]["scores"]["primary"]["native"]
    for r in d["records"]:
        r["packed"]["scores"]["primary"]["native"] = target[:]
    d["records"][-2]["packed"]["scores"]["primary"]["native"][1] -= 0.001
    assert next(audit.time_to_control(old, d))["rms_step"] == 3000
    d["records"][-1]["packed"]["scores"]["primary"]["native"][0] += 0.001
    assert next(audit.time_to_control(old, d))["speedup"] == ""
