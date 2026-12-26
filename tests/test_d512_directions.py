"""A phase must clear every timing group, even when its median passes."""

import json
from pathlib import Path

import pytest

from benchmarks import report_d512_directions as audit


def result(name, role):
    file = (
        Path(__file__).resolve().parents[1]
        / audit.ROOT
        / "directions"
        / f"{name}-{role}.json"
    )
    return json.loads(file.read_text())


def test_tampered_pass():
    r = result("d512-m32-0", "qkv")
    score = audit.verify(r, "qkv", 32768, False)
    assert not score["forward_pass"] and score["backward_pass"]
    r["passed"] = [True, True]
    with pytest.raises(ValueError, match="Inconsistent"):
        audit.verify(r, "qkv", 32768, False)


def test_bank_shape():
    r = result("d512-m32-0", "panels")
    assert audit.verify(r, "panels", 32768, False)["pass_both"]
    r["nv"]["dx_panel"] = 0
    with pytest.raises(ValueError, match="Incorrect expert"):
        audit.verify(r, "panels", 32768, False)


def test_reversed_order_and_checks():
    r = result("d512-m16-1", "out")
    assert audit.verify(r, "out", 16384, True)["pass_both"]
    with pytest.raises(ValueError, match="timing sequence"):
        audit.verify(r, "out", 16384, False)
    r["checks"]["nv"][1][0][0] = 0.2
    with pytest.raises(ValueError, match="Numerical"):
        audit.verify(r, "out", 16384, True)
