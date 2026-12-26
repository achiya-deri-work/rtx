"""Audit paired precision timings, solver controls and H128 layer comparisons."""

import pytest

from benchmarks.report_situ_h128_batch import (
    ROOT,
    check,
    load,
    phase_rows,
    report,
    save,
    validate_variant,
)


def test_batch_archive(tmp_path):
    data = report()
    assert len(data["timings"]) == 26
    assert len(data["speedups"]) == 13
    assert len(data["panels"]) == 9
    assert len(data["layers"]) == 48
    save(tmp_path, data)
    for key in data:
        assert (tmp_path / f"{key}.csv").read_bytes() == (
            ROOT / f"{key}.csv"
        ).read_bytes()


@pytest.mark.parametrize(
    "field", ["bank", "orders", "schedule", "timing", "history", "checks"]
)
def test_reject_changed_run(field):
    old = load(ROOT / "hpool128x32.json")
    new = load(ROOT / "hpool128x32stripe.json")
    if field == "bank":
        new["bank"][1] //= 2
    elif field == "orders":
        new["orders"][0] = new["orders"][1]
    elif field == "schedule":
        new["schedule"]["gram_k"] = 64
    elif field == "timing":
        new["groups"][2]["publish"][3] = float("inf")
    elif field == "history":
        new["history"]["mx"][80][0] += 0.001
    else:
        new["checks"][1]["validation"]["publish"][1] += 0.001
    with pytest.raises(AssertionError):
        check(new, 128, 32768)
        validate_variant(new, old, "stripe")


def test_routed_needs_all_gradients_and_groups():
    routed = load(ROOT / "layers64x32.json")["routed"]
    routed["checks"]["nv"].pop()
    with pytest.raises(AssertionError):
        list(phase_rows(64, "routed", routed))
    routed = load(ROOT / "layers64x32.json")["routed"]
    routed["groups"][3].pop()
    with pytest.raises(AssertionError):
        list(phase_rows(64, "routed", routed))
