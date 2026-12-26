"""Check the E128 scale controls, including the two different event protocols."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.report_situ_h128_scale import (
    CONTROL,
    check_match,
    load,
    summary,
    verify,
)
from benchmarks.situ_h128_front import install_core
from rtx import routing


def test_tall_scope():
    assert routing._wide_columns(65536, 128)
    assert routing._flat_striped_items(65536, 128, 128, 4, 8) == 1024
    assert not routing._byte_columns(65536, 128)
    assert not routing._wide_columns(65536, 64)
    assert not routing._wide_columns(65535, 128)
    assert not routing._flat_striped_items(65536, 128, 128, 4, 16)
    assert routing._flat_striped_items(32768, 128, 128, 4, 8) == 512


def test_sdpa_128_sequences():
    model = SimpleNamespace(layers=[])
    install_core(model, 128, 512, None, packed_grad=True)
    with pytest.raises(ValueError, match="1-64"):
        install_core(model, 128, 512, object())
    with pytest.raises(ValueError, match="1-128"):
        install_core(model, 129, 512, None)


def test_scale_controls():
    ref = load(CONTROL)
    actual = deepcopy(ref)

    def check():
        verify("origin", actual, ref, ref["device"], (ref["data"], ref["validation"]))

    check()
    row = summary("origin", actual)
    assert row["speed"] == row["mx_p50_ms"] / row["nv_p50_ms"]
    actual["inline_phases"] = True
    with pytest.raises(ValueError, match="workload"):
        check()
    actual["inline_phases"] = False
    actual["bank"][1] *= 2
    with pytest.raises(ValueError, match="workload"):
        check()
    actual["history"]["publish"][-1][0] += 1e-5
    with pytest.raises(ValueError, match="trajectory"):
        check_match(actual, ref)


def test_order_and_blocks_of_the_scale_archive():
    from benchmarks.report_situ_h128_scale import ROOT, columns

    root = CONTROL.parents[1] / "scale"
    ref = load(CONTROL)
    second = load(ROOT / "hdxorder64.json")["device"]
    fallback = load(root / "base.json")
    wide = load(root / "long.json")
    check_match(wide, fallback)
    for name, r in (("long", wide), ("base", fallback)):
        verify(name, r, ref, ref["device"], (fallback["data"], fallback["validation"]))
    for name in ("shallow", "deep"):
        r = load(root / f"{name}.json")
        verify(name, r, ref, second, (ref["data"], ref["validation"]))
        r["orders"][0] = r["orders"][1]
        with pytest.raises(ValueError, match="pairing"):
            verify(name, r, ref, second, (ref["data"], ref["validation"]))
    data = load(root / "columns.json")
    assert len(list(columns(data, ref["device"]))) == 3
    data["timings"][0]["samples"][0]["us"] = -1
    with pytest.raises(ValueError, match="timing"):
        list(columns(data, ref["device"]))


def test_projection_selection_rejects_changes(tmp_path):
    import json

    from benchmarks.compare_situ_h128_scale import projections

    root = CONTROL.parents[1] / "scale/profile"
    ref = load(CONTROL)
    selected = projections(root, ref)
    assert selected == load(root / "winner.json")["selected"]
    raw = load(root / "output.json")
    for mode in ("nv", "mx"):
        trial = deepcopy(raw)
        if mode == "nv":
            trial["selected"]["outnv"][1] = "k256"
        else:
            trial["screen"]["mx"][0]["exact"] = False
        (tmp_path / "output.json").write_text(json.dumps(trial))
        with pytest.raises(ValueError, match="projection"):
            projections(tmp_path, ref)
