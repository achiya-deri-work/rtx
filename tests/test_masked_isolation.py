"""Rebuild the independent precision switches and reject mismatched controls."""

import json

import pytest

from benchmarks.report_masked_isolation import CONTROL, paired, report

ROOT = CONTROL.parent / "isolation"


def test_rebuild_isolation(tmp_path):
    for source in ROOT.glob("*.json"):
        (tmp_path / source.name).symlink_to(source.resolve())
    report(tmp_path)
    for name in ("updates", "summary", "curves", "interactions"):
        assert (tmp_path / f"{name}.csv").read_bytes() == (
            ROOT / f"{name}.csv"
        ).read_bytes()


@pytest.mark.parametrize(
    "field", ("history", "scope", "router", "qk_norm", "plan", "validation")
)
def test_reject_changed_control(field):
    ref = json.loads((CONTROL / "mlm741adamw0.json").read_text())
    d = json.loads((ROOT / "projections741-gpu0.json").read_text())
    args = ("projections", (CONTROL.parent / "maskstack0.json").read_bytes(), 0, 741)
    paired(ref, d, *args)
    if field == "history":
        d["history"]["mx"][11][2] += 0.1
    elif field == "scope":
        d["nv_scope"] = "ffn"
    elif field == "router":
        d["router"]["sinkhorn_tokens"] = 8192
    elif field == "qk_norm":
        d[field] = None
    elif field == "plan":
        d["plans"]["publish"] = ref["plans"]["publish"]
    else:
        d["checks"][-1]["validation"]["mx"][1] += 0.01
    with pytest.raises(AssertionError):
        paired(ref, d, *args)


def test_hybrid_cannot_enter_full_nv_comparison():
    from benchmarks.report_e32_masked import measurements

    screen = (CONTROL.parent / "maskstack0.json").read_bytes()
    for scope in ("projections", "ffn"):
        d = json.loads((ROOT / f"{scope}741-gpu0.json").read_text())
        with pytest.raises(AssertionError):
            measurements(d, screen, 0, 741, sample=True)
