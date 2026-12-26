"""CPU guards for fixed 4/6 arithmetic and schedule selection."""

import pytest

from benchmarks.compare_eden_pack import choose_pack
from benchmarks.probe_eden_pack import FastPack, scale_check


def test_fixed_pack_domain():
    assert scale_check() == {
        "distinct_peaks": 32640,
        "normal_scales": 119,
        "factors": 2,
    }
    with pytest.raises(ValueError):
        FastPack(512, False, "rcp")
    with pytest.raises(ValueError):
        FastPack(512, True, "rn")


def test_independent_screen_for_asymmetric_projection():
    timings = {
        k: [float(n)] * 16
        for n, k in enumerate(("base", "rcp", "bf", "scale"), start=1)
    }
    timings["rcp"][0] = 1000.0
    doc = {"rows": [{"shape": [4096, 1536, 512], "us": timings}]}
    assert choose_pack(doc, (4096, 512, 1536)) == "rcp"
    with pytest.raises(ValueError):
        choose_pack(doc, (4096, 1536, 512))
    timings["bf"][0] = float("nan")
    with pytest.raises(ValueError):
        choose_pack(doc, (4096, 512, 1536))
