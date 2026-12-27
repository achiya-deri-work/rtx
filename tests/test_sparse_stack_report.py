"""Offline checks for the original and vector QKV sparse profiles."""

import gzip
import json
from pathlib import Path

import pytest

from benchmarks.sparse_stack_report import label, overlap_adjustment


def test_qkv_overlap_is_charged_once():
    def gemm(start, end):
        return {"start": start, "end": end, "name": "PingPong"}

    kernels = [gemm(0, 50_000), gemm(32_000, 82_000)]
    discount, gaps = overlap_adjustment(kernels, [{"start": 85_000, "end": 86_000}])
    assert discount == {0: 9, 1: 9}
    assert gaps == 3
    with pytest.raises(ValueError, match="concurrent"):
        overlap_adjustment(kernels, [{"start": 44_000, "end": 45_000}])
    with pytest.raises(ValueError, match="concurrent"):
        overlap_adjustment(kernels[:1], [{"start": 48_000, "end": 53_000}])


@pytest.mark.parametrize("name", ["sparse_stack", "sparse_stack_arm_d"])
def test_sparse_trace_accounting(name):
    path = Path(__file__).resolve().parents[1] / "docs" / f"{name}.json.gz"
    with gzip.open(path) as f:
        report = json.load(f)
    rows = report["rows"]
    fields = ("phase", "component", "op", "layer")
    inputs = [{k: v for k, v in r.items() if k not in fields} for r in rows]
    for actual, expected in zip(label(inputs), rows, strict=True):
        assert all(actual[k] == expected[k] for k in fields)
        assert ("counters" in expected) == (actual["op"] != "Repair condition")
    for i, step in enumerate(report["steps"]):
        busy = sum(r["samples"][i] for r in rows)
        extra = sum(step[k][2] for k in ("D2D", "H2D", "MEMSET"))
        assert busy + extra + step["gap_us"] == pytest.approx(step["us"])
        if name == "sparse_stack_arm_d":
            raw = sum(r["raw_samples"][i] for r in rows)
            assert raw - busy == pytest.approx(step["overlap_us"])
            assert step["overlap_us"] > 0
    assert all(
        check["route"] == report["timing"]["route"]
        for check in report["checks"].values()
    )


def test_route_first_trace_preserves_other_kernel_labels():
    path = Path(__file__).resolve().parents[1] / "docs/sparse_stack_arm_d.json.gz"
    with gzip.open(path) as f:
        rows = json.load(f)["rows"]
    for i, row in enumerate(rows):
        if "RouteFromIndex" in row["name"]:
            assert "Preparetokens" in rows[i - 1]["name"]
            rows[i - 1], rows[i] = rows[i], rows[i - 1]
    fields = ("phase", "component", "op", "layer")
    inputs = [{k: v for k, v in r.items() if k not in fields} for r in rows]
    for actual, expected in zip(label(inputs), rows, strict=True):
        assert all(actual[k] == expected[k] for k in fields)
