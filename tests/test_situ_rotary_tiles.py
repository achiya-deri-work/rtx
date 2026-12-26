"""Check the controls for numerical and implementation-only comparisons."""

from copy import deepcopy

import pytest

from benchmarks.report_situ_rotary_tiles import ROOT, load, router_pair, verify


@pytest.fixture
def run():
    return load(ROOT / "share_dy/new32.json")


def test_rejects_trajectory_change_for_tiling(run):
    tiled = dict(deepcopy(run), qk_tiles=2)
    verify(tiled, run)
    tiled["history"]["publish"][267][0] += 0.001
    with pytest.raises(ValueError, match="history"):
        verify(tiled, run)


@pytest.mark.parametrize(
    "field",
    [
        "seed",
        "opt",
        "init",
        "data",
        "validation",
        "selected",
        "bank",
        "qk_tiles",
        "share_dy",
        "device",
        "orders",
    ],
)
def test_router_controls(run, field):
    run["qk_tiles"] = 2
    mixed = dict(deepcopy(run), router_projection="bf16_fp32")
    mixed["checks"][-1]["validation"]["publish"][0] += 0.1
    rows = list(router_pair(mixed, run))
    assert len(rows) == 10 and rows[-1]["delta_loss"] == pytest.approx(0.1)
    mixed[field] = None
    with pytest.raises((ValueError, AssertionError)):
        list(router_pair(mixed, run))


def test_published_arm_can_supply_time_control():
    from benchmarks import report_situ_h128_learning as learning
    from benchmarks.report_situ_h128_pool import ROOT as cohort

    ref = load(ROOT / "hdxorder128.json")
    d = load(cohort / "e128_muon/publish711.json")
    # This historical run followed the MXFP8 budget. Restrict its observations
    # to the fixed schedule to exercise the new control role.
    d["history"] = d["history"][:3000]
    d["intervals"] = [v for v in d["intervals"] if v[0] <= 3000]
    d["consumed"] = d["data"]
    d["budget"] = []
    d["step"] = 3000

    def check(role):
        learning.audit(
            d, 128, "muon", 711, "publish", study=cohort, pool=ref, time_control=role
        )

    check(True)
    with pytest.raises(AssertionError):
        check(False)
    with pytest.raises(AssertionError):
        check(None)
