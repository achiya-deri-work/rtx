"""Keep the trajectory, timing and weaker phase checks independent."""

import pytest

from benchmarks.report_d512_native import ROOT, audit_phases, load, phase_rows, update


@pytest.mark.parametrize("size", [8, 16, 32])
def test_model(size):
    run = load(ROOT / f"model{size}.json")
    first, second = update(run)
    assert (first["control"], second["control"]) == ("prior", "mx")
    assert first["minimum"] > 1
    assert (second["minimum"] >= 1.30) == (size >= 16)
    if size != 16:
        assert (
            len(
                list(
                    audit_phases(ROOT / f"clock{size}.json", ROOT / f"model{size}.json")
                )
            )
            == 2
        )


@pytest.mark.parametrize("change", ["loss", "rng", "role", "order", "state", "timing"])
def test_damaged_control(change):
    run = load(ROOT / "model8.json")
    if change == "loss":
        run["nv"]["history"][52][0] += 1e-5
    elif change == "rng":
        run["models"]["nv"]["rng"] = "other"
    elif change == "role":
        run["counts"]["o"] -= 1
    elif change == "order":
        run["vs_mx"]["groups"][0]["order"] = "AABB"
    elif change == "state":
        run["models"]["prior"]["end"] = "changed"
    else:
        run["vs_mx"]["summary"]["ratios"][1] += 0.1
    with pytest.raises(AssertionError):
        list(update(run))


@pytest.mark.parametrize("stripe", [False, True])
def test_faster_backward_does_not_hide_forward_miss(stripe):
    path = ROOT / ("qkv32stripe.json" if stripe else "qkv32.json")
    prior, mx = phase_rows(load(path), "qkv", 32768, False)
    assert prior["b_min"] > 1 and mx["fb_min"] > 1.35
    assert mx["passed"] == stripe
